# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

import unittest
from unittest import mock

import paddle
import paddle.nn as nn

from paddleformers.transformers.tensor_parallel_utils import parallel_matmul


class ParallelMatmulTest(unittest.TestCase):
    def test_single_card_does_not_access_uninitialized_fleet_group(self):
        x = paddle.randn([2, 3])
        weight = nn.Linear(3, 5, bias_attr=False).weight

        with mock.patch(
            "paddleformers.transformers.tensor_parallel_utils.fleet.get_hybrid_communicate_group",
            side_effect=AssertionError("fleet is not initialized"),
        ) as get_group:
            actual = parallel_matmul(
                x,
                weight,
                transpose_y=False,
                tensor_model_parallel_size=1,
                tensor_parallel_output=False,
            )

        expected = paddle.matmul(x, weight)
        self.assertTrue(paddle.allclose(actual, expected))
        get_group.assert_not_called()

    def test_omitted_parallel_size_uses_fleet_group(self):
        x = paddle.randn([2, 3])
        weight = nn.Linear(3, 5, bias_attr=False).weight
        weight.is_distributed = True
        hcg = mock.Mock()
        hcg.get_model_parallel_world_size.return_value = 2
        group = hcg.get_model_parallel_group.return_value
        local_logits = paddle.matmul(x, weight)

        for parallel_output in (True, False):
            with self.subTest(tensor_parallel_output=parallel_output), mock.patch(
                "paddleformers.transformers.tensor_parallel_utils.fleet.get_hybrid_communicate_group",
                return_value=hcg,
            ), mock.patch(
                "paddle.distributed.collective._c_identity", side_effect=lambda value, group: value
            ), mock.patch(
                "paddle.distributed.collective._c_concat",
                side_effect=lambda value, group: paddle.concat([value, value], axis=-1),
            ) as concatenate:
                actual = parallel_matmul(x, weight, tensor_parallel_output=parallel_output)

            expected = local_logits if parallel_output else paddle.concat([local_logits, local_logits], axis=-1)
            self.assertTrue(paddle.allclose(actual, expected))
            if parallel_output:
                concatenate.assert_not_called()
            else:
                concatenate.assert_called_once()
                self.assertIs(concatenate.call_args.kwargs["group"], group)

        self.assertEqual(hcg.get_model_parallel_world_size.call_count, 2)

    def test_omitted_parallel_size_without_fleet_uses_local_matmul(self):
        x = paddle.randn([2, 3])
        weight = nn.Linear(3, 5, bias_attr=False).weight
        with mock.patch(
            "paddleformers.transformers.tensor_parallel_utils.fleet.get_hybrid_communicate_group",
            side_effect=AttributeError("fleet is not initialized"),
        ):
            actual = parallel_matmul(x, weight, tensor_parallel_output=False)
        self.assertTrue(paddle.allclose(actual, paddle.matmul(x, weight)))


if __name__ == "__main__":
    unittest.main()
