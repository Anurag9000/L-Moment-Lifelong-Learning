import runpy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODULE = runpy.run_path(str(ROOT / "experiments/run_real_data_protocol_v2.py"))
MODULE_V3 = runpy.run_path(str(ROOT / "experiments/run_real_data_protocol_v3.py"))


def test_bundled_wine_split_keeps_features_finite_and_hashable():
    train, test, test_y, metadata = MODULE["_dataset_split"]("wine", seed=7)
    assert train.shape[1] == 13
    assert test.shape[1] == 13
    assert len(test) == len(test_y)
    assert np.isfinite(train).all() and np.isfinite(test).all()
    assert len(metadata["feature_sha256"]) == 64
    assert metadata["split"].startswith("70/30 stratified")
    assert metadata["feature_sha256"] == MODULE["_dataset_split"]("wine", seed=9)[3]["feature_sha256"]


def test_uc_digit_csv_parser_keeps_64_features_separate_from_target(tmp_path):
    rows = np.zeros((3, 65), dtype=int)
    rows[:, :64] = np.arange(64) % 17
    rows[:, 64] = [0, 5, 9]
    path = tmp_path / "optdigits.tra"
    np.savetxt(path, rows, delimiter=",", fmt="%d")
    parsed = MODULE["_parse_optdigits"](path)
    assert parsed.shape == (3, 65)
    np.testing.assert_array_equal(parsed[:, :64], rows[:, :64])
    np.testing.assert_array_equal(parsed[:, 64], [0, 5, 9])


def test_digit_training_subset_is_seeded_without_using_target_values():
    rows = np.zeros((30, 65), dtype=int)
    rows[:, :64] = np.arange(30)[:, None] % 17
    rows[:, 64] = np.arange(30) % 10
    first, indices = MODULE["_sample_training_rows"](rows, seed=11, limit=12)
    repeated, repeated_indices = MODULE["_sample_training_rows"](rows, seed=11, limit=12)
    assert len(np.unique(indices)) == 12
    np.testing.assert_array_equal(indices, repeated_indices)
    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(first, rows[indices])
    changed_targets = rows.copy()
    changed_targets[:, 64] = 9 - changed_targets[:, 64]
    same_features, same_indices = MODULE["_sample_training_rows"](
        changed_targets, seed=11, limit=12)
    np.testing.assert_array_equal(indices, same_indices)
    np.testing.assert_array_equal(first[:, :64], same_features[:, :64])


def test_order_five_and_ten_feature_adapters_are_train_fitted_and_finite():
    train, test, _, _ = MODULE["_dataset_split"]("wine", seed=3)
    for variant in ("LM5", "LM10", "MOM5", "MOM10", "NAIVE"):
        augmented_train, augmented_test = MODULE["_augment"](train, test, variant)
        order = 10 if variant in ("LM10", "MOM10") else 5
        expected_dimensions = (train.shape[1] + order - 2
                               if variant in ("LM5", "LM10", "MOM5", "MOM10") else None)
        assert augmented_train.shape[1] == augmented_test.shape[1]
        assert augmented_train.shape[0] == len(train)
        assert np.isfinite(augmented_train).all() and np.isfinite(augmented_test).all()
        if expected_dimensions is not None:
            assert augmented_train.shape[1] == expected_dimensions
        else:
            assert augmented_train.shape[1] > train.shape[1]


def test_high_order_adapter_bounds_extreme_heldout_power_features():
    train, test, _, _ = MODULE["_dataset_split"]("wine", seed=3)
    _, transformed = MODULE["_augment"](train, test * 1e6, "LM10")
    higher_order = transformed[:, train.shape[1]:]
    assert np.isfinite(higher_order).all()
    assert np.max(np.abs(higher_order)) <= 8.0


def test_kmeans_reference_does_not_require_reconstruction_dimensions():
    train, test, _, _ = MODULE["_dataset_split"]("wine", seed=3)
    output = MODULE["_fit_method"](
        "KMeans", train, test, {"n_clusters": 3, "n_init": 10}, seed=3)
    assert output["predictions"].shape == (len(test),)


def test_real_kde_variants_are_finite_and_have_explicit_activation_receipts():
    train, test, _, _ = MODULE["_dataset_split"]("wine", seed=5)
    projector = MODULE["PCA"](n_components=2, random_state=5).fit(train)
    data = {"train_features": projector.transform(train),
            "test_features": projector.transform(test)}
    rows = MODULE["_kde_runner"](data, 5, {}, MODULE["VARIANTS"])
    assert rows["ORIGINAL"]["mechanism_active"] is False
    assert all(rows[name]["mechanism_active"] is True for name in MODULE["VARIANTS"][1:])
    assert all(np.isfinite(row["output"]["log_density"]).all() for row in rows.values())


def test_v3_additional_clustering_references_predict_heldout_rows():
    train, test, test_y, metadata = MODULE_V3["_dataset_split"]("wine", seed=5)
    config = {"n_clusters": metadata["n_clusters"]}
    for method in ("MiniBatchKMeans", "Birch"):
        output = MODULE_V3["_fit_method"](method, train, test, config, seed=5)
        assert output["predictions"].shape == (len(test_y),)
        assert np.isfinite(output["predictions"]).all()
        if method == "MiniBatchKMeans":
            assert np.isfinite(output["inertia"])
        else:
            assert output["subcluster_count"] > 0
    assert MODULE_V3["_scorer"]("Birch", 0)(
        "ORIGINAL", {"predictions": np.zeros(len(test_y), dtype=int)},
        {"test_labels": test_y},
    )["coverage"] == 1.0
