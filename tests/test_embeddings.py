import numpy as np
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from imagetrace.embeddings import SSCDExtractor, extract_sscd_features


class TinyModel(torch.nn.Module):
    def forward(self, images):
        value = images.mean(dim=(1, 2, 3)).unsqueeze(1) + 2
        return value.repeat(1, 512)


def test_embedding_shape_normalization_and_resume(tmp_path):
    model_path = tmp_path / "model.pt"
    model = torch.jit.trace(TinyModel(), torch.zeros(1, 3, 320, 320))
    model.save(str(model_path))
    images = [{"image_id": "R001", "path": "tests/fixtures/images/R001.png",
               "role": "reference", "split": "reference", "valid": True}]
    extractor = SSCDExtractor(model_path, "cpu")
    vectors = extractor.extract([images[0]["path"]], 1)
    assert vectors.shape == (1, 512)
    assert vectors.dtype == np.float32 and np.isfinite(vectors).all()
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    config = {"sscd": {"model_path": str(model_path), "device": "cpu",
                        "embedding_dim": 512, "image_size": 320, "batch_size": 1}}
    assert extract_sscd_features(images, config, tmp_path)["features"] == 1
    assert extract_sscd_features(images, config, tmp_path)["resumed_images"] == 1
    assert pq.read_table(tmp_path / "sscd_features.parquet").num_rows == 1
