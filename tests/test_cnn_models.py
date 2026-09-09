from __future__ import annotations

import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch not installed")
class CNNModelTests(unittest.TestCase):
    def test_forward_shape(self) -> None:
        import torch

        from src.semg_pipeline.cnn_models import ShapeCNN1D

        model = ShapeCNN1D(4, 3)
        output = model(torch.zeros(2, 4, 600))
        self.assertEqual(tuple(output.shape), (2, 3))

    def test_multiscale_residual_forward_shape(self) -> None:
        import torch

        from src.semg_pipeline.cnn_models import MultiScaleResidualShapeCNN

        model = MultiScaleResidualShapeCNN(4, 3)
        output = model(torch.zeros(2, 4, 600))
        self.assertEqual(tuple(output.shape), (2, 3))

    def test_all_shape_variants_forward(self) -> None:
        import torch

        from src.semg_pipeline.cnn_models import ShapeVariantModel

        raw = torch.zeros(2, 4, 600); size = torch.tensor([0, 5]); features = torch.zeros(2, 80); hand = torch.tensor([0, 1])
        for variant in ("ordinary", "size_embedding", "size_embedding_groupnorm", "size_embedding_small_groupnorm", "size_embedding_groupnorm_coral", "size_embedding_groupnorm_supcon", "multitask", "size_specific_heads", "dual_representation", "feature_fusion", "phase_dual", "size_specific_supcon", "size_specific_groupnorm", "envelope_dual", "size_group_experts", "size_specific_coral", "size_specific_adversarial", "size_hand_embedding", "size_hand_specific_heads", "size_film", "size_hand_film", "size_specific_label_smoothing", "size_specific_mixup", "size_specific_time_shift", "size_specific_adabn", "stft_dual", "file_ssl_pretrain", "size_specific_mixstyle", "tcn_mixup", "eegnet_mixup", "inceptiontime_mixup", "shared_size_residual_mixup"):
            model = ShapeVariantModel(variant)
            logits, auxiliary = model(raw, size, raw, features, hand)
            self.assertEqual(tuple(logits.shape), (2, 3))
            self.assertEqual(auxiliary is not None, variant in {"multitask", "size_specific_supcon", "size_specific_coral", "size_specific_adversarial", "file_ssl_pretrain", "size_embedding_groupnorm_coral", "size_embedding_groupnorm_supcon"})


if __name__ == "__main__":
    unittest.main()
