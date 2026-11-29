"""Build the first cross-domain algorithm catalog without implying coverage.

Each row is a candidate baseline contract. Only rows explicitly linked to the
synthetic pilot have an executed adapter; all other adapters remain planned.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

# id, domain, task family, canonical method, reference API, applicability,
# rationale, input condition, pilot method name
METHODS = [
    ("CL-01", "classical_ml", "clustering", "KMeans", "sklearn.cluster.KMeans", "augment", "Append train-fitted L-shape features while preserving Euclidean KMeans and its original branch.", "numeric feature vectors", "KMeans"),
    ("CL-02", "classical_ml", "clustering", "MiniBatchKMeans", "sklearn.cluster.MiniBatchKMeans", "augment", "Use a matched train-fitted feature augmentation; preserve mini-batch updates and initialization.", "numeric feature vectors", None),
    ("CL-03", "classical_ml", "clustering", "GaussianMixture", "sklearn.mixture.GaussianMixture", "augment", "Augment input coordinates; keep the original covariance model and EM objective intact.", "numeric feature vectors", None),
    ("CL-04", "classical_ml", "clustering", "AgglomerativeClustering", "sklearn.cluster.AgglomerativeClustering", "augment", "Augment numeric inputs under a declared metric; preserve linkage and cut rule.", "numeric feature vectors", None),
    ("CL-05", "classical_ml", "clustering", "SpectralClustering", "sklearn.cluster.SpectralClustering", "augment", "Apply moments only through declared input features; preserve affinity construction and eigensolver.", "numeric features and fixed affinity protocol", None),
    ("CL-06", "classical_ml", "clustering", "DBSCAN", "sklearn.cluster.DBSCAN; Ester et al. (1996), KDD-96, pp. 226-231", "augment", "Preserve density connectivity and core-point expansion; calibrate epsilon without labels and report noise coverage.", "numeric feature vectors", None),
    ("CL-07", "classical_ml", "clustering", "OPTICS", "sklearn.cluster.OPTICS", "augment", "Preserve reachability ordering and report the exact cluster extraction rule.", "numeric feature vectors", None),
    ("CL-08", "classical_ml", "clustering", "Birch", "sklearn.cluster.Birch", "augment", "Keep the clustering-feature-tree update rule; report memory and threshold selection.", "numeric feature vectors", None),
    ("CL-09", "classical_ml", "clustering", "MeanShift", "sklearn.cluster.MeanShift", "augment", "Use a matched bandwidth procedure after the declared feature transform.", "numeric feature vectors", None),
    ("CL-10", "classical_ml", "clustering", "AffinityPropagation", "sklearn.cluster.AffinityPropagation", "augment", "Preserve preference and damping selection, fitted without evaluation labels.", "numeric feature vectors", None),
    ("CL-11", "classical_ml", "clustering", "K-medoids PAM", "custom PAM BUILD + exhaustive SWAP; Kaufman and Rousseeuw (1990), ch. 2", "augment", "Retain the medoid objective and dissimilarity; evaluate train-fitted L-moment feature geometry as an explicit augmentation.", "numeric feature vectors with n small enough for a full pairwise distance matrix", None),
    ("CL-12", "classical_ml", "clustering", "CLARA", "custom sampled PAM candidate generation with full-training-set scoring; Kaufman and Rousseeuw (1990), ch. 3", "augment", "Preserve sampled medoid search and full-data candidate scoring; fit any moment feature geometry on training data only.", "numeric feature vectors; sampled PAM candidate sets", None),
    ("CL-13", "classical_ml", "clustering", "CLARANS", "custom randomized medoid-neighbor search; Ng and Han (1994), section 3.2", "augment", "Preserve randomized one-medoid/one-nonmedoid search and sum-of-dissimilarities objective; fit feature geometry on training data only.", "numeric feature vectors with medoid partition objective", None),
    ("CL-14", "classical_ml", "clustering", "Fuzzy C-means", "custom Bezdek-style fuzzy squared-error objective and alternating updates; Bezdek (1981), doi:10.1007/978-1-4757-0450-1", "augment", "Preserve fuzzy membership and weighted-centroid updates; test moments only as train-fitted input augmentation.", "numeric feature vectors and known cluster count", None),
    ("CL-15", "classical_ml", "clustering", "Fuzzy C-means++", "K-means++-seeded Fuzzy C-means; Stetco, Zeng, and Keane (2015), doi:10.1016/j.eswa.2015.05.014", "augment", "Preserve K-means++ center seeding followed by the fuzzy objective; moments modify only train-fitted input geometry.", "numeric feature vectors and known cluster count", None),
    ("DR-01", "representation", "dimensionality_reduction", "PCA", "sklearn.decomposition.PCA", "wrapper", "L-moments may rank or select a PCA representation; the covariance-eigenvector reference remains unchanged.", "numeric feature vectors", "PCA"),
    ("DR-02", "representation", "dimensionality_reduction", "FastICA", "sklearn.decomposition.FastICA", "wrapper", "L-moments may select components or score held-out projections; do not replace the ICA objective silently.", "numeric feature vectors", "FastICA"),
    ("DR-03", "representation", "dimensionality_reduction", "KernelPCA", "sklearn.decomposition.KernelPCA", "wrapper", "Use L-moments only for declared component selection or downstream features; preserve the kernel eigensystem.", "numeric feature vectors and fixed kernel", None),
    ("DR-04", "representation", "dimensionality_reduction", "SparsePCA", "sklearn.decomposition.SparsePCA", "wrapper", "Keep the sparse reconstruction objective and evaluate any moment-based component-selection wrapper separately.", "numeric feature vectors", None),
    ("DR-05", "representation", "dimensionality_reduction", "NMF", "sklearn.decomposition.NMF", "wrapper", "Preserve nonnegative factorization; moments may select components only when input constraints hold.", "nonnegative numeric features", None),
    ("DR-06", "representation", "dimensionality_reduction", "TruncatedSVD", "sklearn.decomposition.TruncatedSVD", "wrapper", "Retain the low-rank reference and restrict moment use to downstream feature selection.", "sparse or numeric feature matrix", None),
    ("AD-01", "anomaly_detection", "outlier_detection", "IsolationForest", "sklearn.ensemble.IsolationForest", "augment", "Append train-fitted distribution-shape features and preserve the tree isolation score.", "numeric feature vectors with held-out anomaly labels", "IsolationForest"),
    ("AD-02", "anomaly_detection", "outlier_detection", "LocalOutlierFactor novelty", "sklearn.neighbors.LocalOutlierFactor(novelty=True)", "augment", "Preserve neighborhood scoring; fit all transforms and reference neighborhoods on training data only.", "numeric feature vectors with train and held-out splits", "LocalOutlierFactor"),
    ("AD-03", "anomaly_detection", "outlier_detection", "OneClassSVM", "sklearn.svm.OneClassSVM", "augment", "Keep the one-class margin objective and tune kernel parameters on a separate validation split.", "numeric feature vectors", None),
    ("AD-04", "anomaly_detection", "outlier_detection", "EllipticEnvelope", "sklearn.covariance.EllipticEnvelope", "augment", "Preserve robust covariance fitting and distinguish moment features from robust location/scatter.", "numeric feature vectors with adequate support", None),
    ("AD-05", "anomaly_detection", "outlier_detection", "HBOS", "pyod.models.hbos.HBOS", "augment", "Keep the histogram score intact; moment features must be fitted on normal training data only.", "numeric feature vectors", None),
    ("AD-06", "anomaly_detection", "outlier_detection", "ECOD", "pyod.models.ecod.ECOD", "augment", "Preserve empirical tail scoring and compare feature augmentation under matched calibration.", "numeric feature vectors", None),
    ("CD-01", "change_detection", "stream_monitoring", "Window statistic shift pilot", "experiments/cross_family_lm_benchmark.py:window_statistic_shift", "wrapper", "Compare windows with L-shape statistics while matching window, threshold calibration, and alarm policy.", "ordered numeric streams with known change times", "window_statistic_shift"),
    ("CD-02", "change_detection", "stream_monitoring", "Page-Hinkley", "river.drift.PageHinkley", "wrapper", "Use an L-moment discrepancy as a separately calibrated gate; preserve the Page-Hinkley baseline.", "ordered scalar or vector residual stream", None),
    ("CD-03", "change_detection", "stream_monitoring", "ADWIN", "river.drift.ADWIN", "wrapper", "Keep adaptive-window logic intact; compare moment alarms at matched false-alarm targets.", "ordered scalar or vector stream", None),
    ("CD-04", "change_detection", "stream_monitoring", "DDM", "river.drift.binary.DDM", "wrapper", "Apply only to a declared error stream or augment its inputs; do not reinterpret the Bernoulli detector as a vector test.", "ordered binary error stream", None),
    ("CD-05", "change_detection", "stream_monitoring", "EDDM", "river.drift.binary.EDDM", "wrapper", "Preserve error-distance detector state; use moments only on a separately declared residual window.", "ordered binary error stream", None),
    ("CD-06", "change_detection", "stream_monitoring", "KSWIN", "river.drift.KSWIN", "wrapper", "Retain the rank-based window test and calibrate any L-moment wrapper independently.", "ordered scalar stream", None),
    ("CD-07", "change_detection", "stream_monitoring", "CUSUM", "custom reference: two-sided tabular CUSUM", "wrapper", "Keep cumulative-sum recursion fixed; test an L-moment trigger as a separate decision channel.", "ordered residual stream with fixed reference target", None),
    ("DE-01", "density_estimation", "density_model", "KernelDensity", "sklearn.neighbors.KernelDensity", "augment", "Use train-only L-shape information to choose or augment bandwidth features; retain held-out log-density scoring.", "numeric samples with a fixed train/validation/test split", "KernelDensity"),
    ("DE-02", "density_estimation", "density_model", "Gaussian KDE", "scipy.stats.gaussian_kde", "core", "Fit or diagnose a distribution under explicit support and bandwidth assumptions using L-moment constraints.", "continuous numeric samples and non-singular covariance", None),
    ("DE-03", "density_estimation", "density_model", "Gaussian mixture density", "sklearn.mixture.GaussianMixture.score_samples", "augment", "Retain the mixture likelihood and compare moment-based initialization or calibration as a separate adapter.", "numeric samples with fixed component-selection protocol", None),
    ("DE-04", "density_estimation", "density_model", "Bayesian Gaussian mixture", "sklearn.mixture.BayesianGaussianMixture.score_samples", "augment", "Preserve variational mixture inference; test moment-based priors or features without changing the baseline silently.", "numeric samples with fixed prior and component cap", None),
    ("DE-05", "density_estimation", "density_model", "Multivariate histogram density", "numpy.histogramdd", "control", "Use as a coarse density control; L-moments can summarize bins but do not replace the histogram estimator.", "low-dimensional numeric support", None),
    ("SU-01", "classical_ml", "supervised_prediction", "LogisticRegression", "sklearn.linear_model.LogisticRegression", "augment", "Append train-fitted class-conditional moment summaries or features; keep train/test separation strict.", "labeled training data and fixed feature representation", None),
    ("SU-02", "classical_ml", "supervised_prediction", "RandomForestClassifier", "sklearn.ensemble.RandomForestClassifier", "augment", "Use moment features as additional inputs; preserve forest fitting and matched tuning budgets.", "labeled training data", None),
    ("SU-03", "classical_ml", "supervised_prediction", "SVC", "sklearn.svm.SVC", "augment", "Keep the margin method and tune its kernel on validation only after any feature augmentation.", "labeled training data", None),
    ("SU-04", "classical_ml", "supervised_prediction", "GaussianNB", "sklearn.naive_bayes.GaussianNB", "augment", "Compare explicit distribution summaries while retaining the Gaussian conditional reference.", "labeled training data", None),
    ("SU-05", "classical_ml", "supervised_prediction", "HistGradientBoostingClassifier", "sklearn.ensemble.HistGradientBoostingClassifier", "augment", "Add fixed train-fitted statistics as features; do not change tree split objectives.", "labeled tabular or embedding data", None),
    ("DL-01", "deep_learning", "neural_prediction", "MLPClassifier", "sklearn.neural_network.MLPClassifier", "augment", "Append standardized train-fitted L-moment features; match architecture, optimizer, and update budget.", "small labeled numeric dataset", "MLPClassifier"),
    ("DL-02", "deep_learning", "representation_learning", "TorchAutoencoder", "experiments/cross_family_lm_benchmark.py:TorchAutoencoder", "augment", "Test auxiliary moment features or loss while preserving the original reconstruction objective and reporting input-dimension effects.", "small numeric feature stream", "TorchAutoencoder"),
    ("DL-03", "deep_learning", "representation_learning", "Variational autoencoder", "custom PyTorch VAE reference (planned)", "augment", "Use an explicit distributional regularizer or encoder features; preserve the evidence lower bound baseline.", "small numeric or image representation with fixed decoder budget", None),
    ("DL-04", "deep_learning", "deep_clustering", "DeepCluster", "custom PyTorch DeepCluster reference (planned)", "augment", "Add moment constraints only to a declared clustering or representation objective; preserve pseudo-label updates.", "unlabeled image/feature dataset", None),
    ("DL-05", "deep_learning", "contrastive_learning", "SimCLR", "custom PyTorch SimCLR reference (planned)", "augment", "Test moment matching as an auxiliary embedding-distribution term while retaining NT-Xent and augmentations.", "unlabeled image dataset with fixed views", None),
    ("DL-06", "deep_learning", "representation_learning", "MLPRegressor autoencoder", "sklearn.neural_network.MLPRegressor", "augment", "Use input-as-target reconstruction with a fixed MLP architecture; report convergence and the effect of added input dimensions.", "small numeric feature vectors with train-only reconstruction targets", None),
    ("GR-01", "graph_learning", "community_detection", "Louvain", "networkx.community.louvain_communities", "not_applicable", "Graph topology alone has no sample-vector L-moment target; only reconsider when node or edge features are part of the declared task.", "featureless graph", None),
    ("GR-02", "graph_learning", "community_detection", "Leiden", "igraph + leidenalg community detection", "not_applicable", "Pure topology partitioning is driven by graph quality objectives; do not force a feature-statistic intervention.", "featureless graph", None),
    ("GR-03", "graph_learning", "graph_clustering", "Spectral graph clustering", "scipy.sparse.linalg.eigsh + sklearn.cluster.KMeans", "wrapper", "A moment-based selection wrapper may score node-feature groups; retain graph Laplacian and clustering reference.", "graph with numeric node features", None),
    ("GR-04", "graph_learning", "node_classification", "GCN", "torch_geometric.nn.GCNConv", "augment", "Use numeric node features or an auxiliary group-distribution loss; preserve message passing and split masks.", "graph with numeric node features and leakage-safe masks", None),
    ("GR-05", "graph_learning", "node_classification", "GraphSAGE", "torch_geometric.nn.SAGEConv", "augment", "Test statistics on sampled neighborhood features; preserve sampling and inductive evaluation protocol.", "graph with numeric node features and inductive split", None),
    ("NL-01", "natural_language", "document_clustering", "TF-IDF + KMeans", "sklearn.feature_extraction.text.TfidfVectorizer + sklearn.cluster.KMeans", "augment", "Apply train-fitted moment summaries to document embeddings or declared sparse features; preserve tokenizer/vocabulary split.", "text documents with train-only vocabulary", None),
    ("NL-02", "natural_language", "topic_modeling", "LatentDirichletAllocation", "sklearn.decomposition.LatentDirichletAllocation", "not_applicable", "Topic-count and word-count likelihoods are discrete; continuous L-moment feature augmentation requires a separately stated embedding task.", "raw count topic model", None),
    ("NL-03", "natural_language", "topic_modeling", "BERTopic", "bertopic.BERTopic", "augment", "Test moments on document embeddings or topic embedding groups; preserve embedding, clustering, and c-TF-IDF stages.", "documents with fixed embedding model and training corpus", None),
    ("NL-04", "natural_language", "embedding_model", "Word2Vec + clustering", "gensim.models.Word2Vec", "augment", "Use moment summaries over token/context embeddings; retain vocabulary and negative-sampling controls.", "tokenized text with fixed train vocabulary", None),
    ("GN-01", "generative_modeling", "generative_model", "GAN", "custom PyTorch GAN reference (planned)", "augment", "Compare L-moment feature matching as an auxiliary loss to the unchanged adversarial objective.", "continuous generated features with fixed critic and data split", None),
    ("GN-02", "generative_modeling", "generative_model", "Normalizing flow", "nflows (planned reference adapter)", "augment", "Use moment matching only as an auxiliary fit diagnostic or loss; retain exact likelihood objective.", "continuous data and invertible architecture", None),
    ("GN-03", "generative_modeling", "generative_model", "DDPM", "custom PyTorch denoising diffusion reference (planned)", "augment", "Evaluate moment constraints on denoised feature distributions separately from the noise-prediction baseline.", "continuous features or small images with fixed noise schedule", None),
    ("TS-01", "temporal_modeling", "sequence_model", "GaussianHMM", "hmmlearn.hmm.GaussianHMM", "augment", "Add state-conditioned residual or emission summaries without changing the HMM transition contract.", "ordered continuous sequence with fixed state-selection policy", None),
    ("TS-02", "temporal_modeling", "forecasting", "ARIMA", "statsmodels.tsa.arima.model.ARIMA", "wrapper", "Use moments on rolling forecast residual windows as a monitoring wrapper; preserve ARIMA fitting.", "ordered univariate time series", None),
    ("TS-03", "temporal_modeling", "state_estimation", "Kalman filter", "filterpy.kalman.KalmanFilter (planned adapter)", "not_applicable", "Linear-Gaussian state updates are defined by first and second moments; higher orders are not an automatic replacement.", "linear-Gaussian state-space model", None),
    ("TS-04", "temporal_modeling", "forecasting", "LSTM forecaster", "custom PyTorch LSTM reference (planned)", "augment", "Test window-distribution features or a separate moment loss; preserve sequence order and forecasting horizon.", "ordered numeric sequences with fixed train/validation/test times", None),
]

PILOT_EXPERIMENT = "cross_family_lm_synthetic_v1"
CLASSES = {"core", "augment", "wrapper", "control", "not_applicable"}
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ALGORITHM_IDS = {
    "KMeans": "CL-01",
    "PCA": "DR-01",
    "FastICA": "DR-02",
    "IsolationForest": "AD-01",
    "LocalOutlierFactor": "AD-02",
    "window_statistic_shift": "CD-01",
    "KernelDensity": "DE-01",
    "MLPRegressor_autoencoder": "DL-06",
}
REAL_DATA_ALGORITHM_IDS = {
    "KMeans": "CL-01",
    "PCA": "DR-01",
    "FastICA": "DR-02",
    "IsolationForest": "AD-01",
    "LocalOutlierFactor": "AD-02",
    "KernelDensity": "DE-01",
    "MLPRegressor_autoencoder": "DL-06",
}
GMM_REAL_DATA_ALGORITHM_ID = "CL-03"
RIVER_CHANGE_ALGORITHM_IDS = {"PageHinkley": "CD-02", "ADWIN": "CD-03"}
NAB_REAL_SERIES_ALGORITHM_IDS = {"PageHinkley": "CD-02", "ADWIN": "CD-03"}
REAL_DATA_V3_ALGORITHM_IDS = {"MiniBatchKMeans": "CL-02", "Birch": "CL-08"}
CLUSTER_REPORT_ALGORITHM_IDS = {
    "KMeans": "CL-01", "MiniBatchKMeans": "CL-02",
    "GaussianMixture": "CL-03", "Birch": "CL-08",
}
NORMAL_ONLY_ANOMALY_IDS = {
    "IsolationForest": "AD-01", "LocalOutlierFactor": "AD-02",
    "OneClassSVM": "AD-03", "EllipticEnvelope": "AD-04",
}
PAM_REAL_DATA_ALGORITHM_ID = "CL-11"
CLARA_REAL_DATA_ALGORITHM_ID = "CL-12"
CLARANS_REAL_DATA_ALGORITHM_ID = "CL-13"
FUZZY_CMEANS_REAL_DATA_ALGORITHM_ID = "CL-14"
FUZZY_CMEANS_PP_REAL_DATA_ALGORITHM_ID = "CL-15"
DBSCAN_REAL_DATA_ALGORITHM_ID = "CL-06"


def build_catalog() -> dict:
    pilot_manifest = json.loads((ROOT / "docs/evidence/cross-family-lm-v1/manifest.json").read_text())
    agglomerative_manifest_path = ROOT / "docs/evidence/agglomerative-real-v1/manifest.json"
    agglomerative_manifest = json.loads(agglomerative_manifest_path.read_text())
    agglomerative_payload = json.loads((ROOT / agglomerative_manifest["result_path"]).read_text())
    assert agglomerative_manifest["experiment_id"] == "agglomerative_realdata_v1"
    assert agglomerative_manifest["variant_observation_count"] == 36
    assert {item["method"] for item in agglomerative_payload["methods"]} == {"AgglomerativeClustering_Ward"}
    protocol_manifest_path = ROOT / "docs/evidence/cross-family-lm-v4/manifest.json"
    protocol_manifest = json.loads(protocol_manifest_path.read_text())
    protocol_payload = json.loads((ROOT / protocol_manifest["result_path"]).read_text())
    protocol_methods = {row["method"] for row in protocol_payload["methods"]}
    assert protocol_methods == set(PROTOCOL_ALGORITHM_IDS)
    pilot_methods = {row["method"] for row in pilot_manifest["config_hashes"]}
    expected_pilot_methods = {row[-1] for row in METHODS if row[-1] is not None}
    assert expected_pilot_methods == pilot_methods
    assert len(expected_pilot_methods) == 9
    real_manifest_path = ROOT / "docs/evidence/cross-family-real-v2/manifest.json"
    real_manifest = json.loads(real_manifest_path.read_text())
    real_payload = json.loads((ROOT / real_manifest["result_path"]).read_text())
    real_methods = {row["method"] for row in real_payload["methods"]}
    assert real_methods == set(REAL_DATA_ALGORITHM_IDS)
    assert real_manifest["variant_observation_count"] == 252
    gmm_manifest_path = ROOT / "docs/evidence/gmm-real-v1/manifest.json"
    gmm_manifest = json.loads(gmm_manifest_path.read_text())
    gmm_payload = json.loads((ROOT / gmm_manifest["result_path"]).read_text())
    assert {item["method"] for item in gmm_payload["methods"]} == {"GaussianMixture"}
    assert gmm_manifest["variant_observation_count"] == 36
    river_manifest_path = ROOT / "docs/evidence/river-change-v1/manifest.json"
    river_manifest = json.loads(river_manifest_path.read_text())
    river_payload = json.loads((ROOT / river_manifest["result_path"]).read_text())
    river_methods = {item["method"] for item in river_payload["methods"]}
    assert river_methods == set(RIVER_CHANGE_ALGORITHM_IDS)
    assert river_manifest["variant_observation_count"] == 36
    nab_manifest_path = ROOT / "docs/evidence/nab-real-series-v1/manifest.json"
    nab_manifest = json.loads(nab_manifest_path.read_text())
    nab_payload = json.loads((ROOT / nab_manifest["result_path"]).read_text())
    assert {item["method"] for item in nab_payload["methods"]} == set(NAB_REAL_SERIES_ALGORITHM_IDS)
    assert nab_manifest["variant_observation_count"] == 24
    real_v3_manifest_path = ROOT / "docs/evidence/cross-family-real-v3/manifest.json"
    real_v3_manifest = json.loads(real_v3_manifest_path.read_text())
    real_v3_payload = json.loads((ROOT / real_v3_manifest["result_path"]).read_text())
    real_v3_methods = {row["method"] for row in real_v3_payload["methods"]}
    assert set(REAL_DATA_V3_ALGORITHM_IDS) <= real_v3_methods
    assert real_v3_manifest["variant_observation_count"] == 324
    cluster_report_manifest_path = ROOT / "docs/evidence/clustering-discovery-reporting-v1/manifest.json"
    cluster_report_manifest = json.loads(cluster_report_manifest_path.read_text())
    cluster_report_payload = json.loads((ROOT / cluster_report_manifest["result_path"]).read_text())
    cluster_report_methods = {row["method"] for row in cluster_report_payload["methods"]}
    assert cluster_report_methods == set(CLUSTER_REPORT_ALGORITHM_IDS)
    assert cluster_report_manifest["variant_observation_count"] == 144
    anomaly_manifest_path = ROOT / "docs/evidence/normal-only-anomaly-real-v2/manifest.json"
    anomaly_manifest = json.loads(anomaly_manifest_path.read_text())
    anomaly_payload = json.loads((ROOT / anomaly_manifest["result_path"]).read_text())
    anomaly_methods = {row["method"] for row in anomaly_payload["methods"]}
    assert anomaly_methods == set(NORMAL_ONLY_ANOMALY_IDS)
    assert anomaly_manifest["variant_observation_count"] == 144
    pam_manifest_path = ROOT / "docs/evidence/kmedoids-pam-real-v3/manifest.json"
    pam_manifest = json.loads(pam_manifest_path.read_text())
    pam_payload = json.loads((ROOT / pam_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / pam_manifest["result_path"]).read_bytes()).hexdigest() == pam_manifest["result_sha256"]
    assert pam_payload["source_revision"] == pam_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / pam_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == pam_manifest[f"{key}_sha256"]
    assert {item["method"] for item in pam_payload["methods"]} == {"KMedoids_PAM"}
    assert pam_manifest["variant_observation_count"] == 36
    assert len(pam_payload["records"]) == 6
    expected_pam_variants = {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"}
    pam_run_ids = set()
    for record in pam_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in pam_run_ids
            pam_run_ids.add(observation["run_id"])
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            metrics = observation["metrics"]
            assert metrics["coverage"] == 1.0 and metrics["converged"] is True
            assert all(math.isfinite(value) for value in metrics.values()
                       if isinstance(value, (int, float)) and not isinstance(value, bool))
    clara_manifest_path = ROOT / "docs/evidence/clara-real-v1/manifest.json"
    clara_manifest = json.loads(clara_manifest_path.read_text())
    clara_payload = json.loads((ROOT / clara_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / clara_manifest["result_path"]).read_bytes()).hexdigest() == clara_manifest["result_sha256"]
    assert clara_payload["source_revision"] == clara_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / clara_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == clara_manifest[f"{key}_sha256"]
    assert {item["method"] for item in clara_payload["methods"]} == {"CLARA"}
    assert clara_manifest["variant_observation_count"] == 36
    assert len(clara_payload["records"]) == 6
    clara_run_ids = set()
    for record in clara_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in clara_run_ids
            clara_run_ids.add(observation["run_id"])
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            assert observation["metrics"]["converged"] is True
            assert observation["metrics"]["coverage"] == 1.0
    clarans_manifest_path = ROOT / "docs/evidence/clarans-real-v1/manifest.json"
    clarans_manifest = json.loads(clarans_manifest_path.read_text())
    clarans_payload = json.loads((ROOT / clarans_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / clarans_manifest["result_path"]).read_bytes()).hexdigest() == clarans_manifest["result_sha256"]
    assert clarans_payload["source_revision"] == clarans_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / clarans_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == clarans_manifest[f"{key}_sha256"]
    assert {item["method"] for item in clarans_payload["methods"]} == {"CLARANS"}
    assert clarans_manifest["variant_observation_count"] == 36
    assert len(clarans_payload["records"]) == 6
    clarans_run_ids = set()
    for record in clarans_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in clarans_run_ids
            clarans_run_ids.add(observation["run_id"])
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            assert observation["metrics"]["converged"] is True
            assert observation["metrics"]["coverage"] == 1.0
            assert observation["metrics"]["local_minima"] == 2
    fcm_manifest_path = ROOT / "docs/evidence/fuzzy-cmeans-real-v1/manifest.json"
    fcm_manifest = json.loads(fcm_manifest_path.read_text())
    fcm_payload = json.loads((ROOT / fcm_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / fcm_manifest["result_path"]).read_bytes()).hexdigest() == fcm_manifest["result_sha256"]
    assert fcm_payload["source_revision"] == fcm_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / fcm_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == fcm_manifest[f"{key}_sha256"]
    failed_attempt = ROOT / fcm_manifest["attempt_history"][0]["audit_path"]
    assert hashlib.sha256(failed_attempt.read_bytes()).hexdigest() == fcm_manifest["attempt_history"][0]["audit_sha256"]
    assert {item["method"] for item in fcm_payload["methods"]} == {"FuzzyCMeans"}
    assert fcm_manifest["variant_observation_count"] == 36
    assert len(fcm_payload["records"]) == 6
    fcm_run_ids = set()
    for record in fcm_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in fcm_run_ids
            fcm_run_ids.add(observation["run_id"])
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            metrics = observation["metrics"]
            assert metrics["coverage"] == 1.0
            assert "full_mapped_accuracy" in metrics and "covered_mapped_accuracy" in metrics
            assert metrics["prequential_status"] == "not_applicable"
            assert metrics["configuration_comparable"] is True
            assert metrics["converged"] is True
    assert fcm_manifest["derived_quality_audit"]["optdigits_all_variants_near_uniform_membership"]
    digits_observations = [observation for record in fcm_payload["records"]
                           if record["dataset_id"] == "digits"
                           for observation in record["observations"]]
    assert len(digits_observations) == 18
    assert all(abs(observation["metrics"]["fuzzy_partition_coefficient"] - 0.1) < 1e-8
               and abs(observation["metrics"]["partition_entropy"] - math.log(10)) < 1e-8
               for observation in digits_observations)
    fcm_multi_manifest_path = ROOT / "docs/evidence/fuzzy-cmeans-multistart-real-v1/manifest.json"
    fcm_multi_manifest = json.loads(fcm_multi_manifest_path.read_text())
    fcm_multi_payload = json.loads((ROOT / fcm_multi_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / fcm_multi_manifest["result_path"]).read_bytes()).hexdigest() == fcm_multi_manifest["result_sha256"]
    assert fcm_multi_payload["source_revision"] == fcm_multi_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / fcm_multi_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == fcm_multi_manifest[f"{key}_sha256"]
    assert fcm_multi_manifest["variant_observation_count"] == 36
    assert len(fcm_multi_payload["records"]) == 6
    fcm_multi_run_ids = set()
    for record in fcm_multi_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in fcm_multi_run_ids
            fcm_multi_run_ids.add(observation["run_id"])
            metrics = observation["metrics"]
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            assert metrics["n_init"] == 5
            assert metrics["coverage"] == 1.0 and metrics["converged"] is True
            assert metrics["prequential_status"] == "not_applicable"
            assert metrics["configuration_comparable"] is True
    multi_digits = [observation for record in fcm_multi_payload["records"]
                    if record["dataset_id"] == "digits" for observation in record["observations"]]
    assert len(multi_digits) == 18
    assert all(abs(item["metrics"]["fuzzy_partition_coefficient"] - 0.1) < 1e-8
               and abs(item["metrics"]["partition_entropy"] - math.log(10)) < 1e-8
               for item in multi_digits)
    fcm_pp_manifest_path = ROOT / "docs/evidence/fuzzy-cmeans-pp-real-v1/manifest.json"
    fcm_pp_manifest = json.loads(fcm_pp_manifest_path.read_text())
    fcm_pp_payload = json.loads((ROOT / fcm_pp_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / fcm_pp_manifest["result_path"]).read_bytes()).hexdigest() == fcm_pp_manifest["result_sha256"]
    assert fcm_pp_payload["source_revision"] == fcm_pp_manifest["source_revision"]
    for key in ("summary", "report"):
        artifact = ROOT / fcm_pp_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == fcm_pp_manifest[f"{key}_sha256"]
    assert {item["method"] for item in fcm_pp_payload["methods"]} == {"FuzzyCMeansPlusPlus"}
    assert fcm_pp_manifest["variant_observation_count"] == 36
    assert len(fcm_pp_payload["records"]) == 6
    fcm_pp_run_ids = set()
    for record in fcm_pp_payload["records"]:
        observations = record["observations"]
        assert {item["variant"] for item in observations} == expected_pam_variants
        for observation in observations:
            assert observation["status"] == "executed"
            assert observation["run_id"] not in fcm_pp_run_ids
            fcm_pp_run_ids.add(observation["run_id"])
            metrics = observation["metrics"]
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
            assert metrics["coverage"] == 1.0 and metrics["converged"] is True
            assert metrics["prequential_status"] == "not_applicable"
            assert metrics["configuration_comparable"] is True
    pp_digits = [observation for record in fcm_pp_payload["records"]
                 if record["dataset_id"] == "digits" for observation in record["observations"]]
    assert len(pp_digits) == 18
    assert all(abs(item["metrics"]["fuzzy_partition_coefficient"] - 0.1) < 1e-8
               and abs(item["metrics"]["partition_entropy"] - math.log(10)) < 1e-8
               for item in pp_digits)
    dbscan_manifest_path = ROOT / "docs/evidence/dbscan-real-v1/manifest.json"
    dbscan_manifest = json.loads(dbscan_manifest_path.read_text())
    dbscan_payload = json.loads((ROOT / dbscan_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / dbscan_manifest["result_path"]).read_bytes()).hexdigest() == dbscan_manifest["result_sha256"]
    assert dbscan_payload["source_revision"] == dbscan_manifest["source_revision"]
    assert {item["method"] for item in dbscan_payload["methods"]} == {"DBSCAN"}
    assert dbscan_manifest["variant_observation_count"] == 36
    assert dbscan_manifest["derived_quality_audit"]["all_training_fits_single_cluster"] is True
    assert dbscan_manifest["derived_quality_audit"]["heldout_ari_nmi_both_zero_count"] == 36
    for key in ("summary", "report"):
        artifact = ROOT / dbscan_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == dbscan_manifest[f"{key}_sha256"]
    expected_variants = {"ORIGINAL", "LM5", "LM10", "MOM5", "MOM10", "NAIVE"}
    for record in dbscan_payload["records"]:
        assert {item["variant"] for item in record["observations"]} == expected_variants
        for observation in record["observations"]:
            metrics = observation["metrics"]
            assert observation["status"] == "executed"
            assert metrics["prequential_status"] == "not_applicable"
            assert metrics["configuration_comparable"] is True
            assert metrics["training_cluster_count"] == 1
            assert metrics["ari"] == 0.0 and metrics["nmi"] == 0.0
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
    dbscan_v2_manifest_path = ROOT / "docs/evidence/dbscan-real-v2/manifest.json"
    dbscan_v2_manifest = json.loads(dbscan_v2_manifest_path.read_text())
    dbscan_v2_payload = json.loads((ROOT / dbscan_v2_manifest["result_path"]).read_text())
    assert hashlib.sha256((ROOT / dbscan_v2_manifest["result_path"]).read_bytes()).hexdigest() == dbscan_v2_manifest["result_sha256"]
    assert dbscan_v2_payload["source_revision"] == dbscan_v2_manifest["source_revision"]
    assert dbscan_v2_manifest["variant_observation_count"] == 36
    assert dbscan_v2_manifest["derived_quality_audit"]["nondegenerate_training_cluster_cells"] == 36
    assert dbscan_v2_manifest["derived_quality_audit"]["selected_epsilon_fallback_cells"] == 0
    for key in ("summary", "report"):
        artifact = ROOT / dbscan_v2_manifest[f"{key}_path"]
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == dbscan_v2_manifest[f"{key}_sha256"]
    for record in dbscan_v2_payload["records"]:
        assert {item["variant"] for item in record["observations"]} == expected_variants
        for observation in record["observations"]:
            metrics = observation["metrics"]
            assert observation["status"] == "executed"
            assert metrics["training_cluster_count"] >= 2
            assert metrics["selection_fallback"] is False
            assert metrics["prequential_status"] == "not_applicable"
            assert metrics["configuration_comparable"] is True
            assert observation["mechanism_active"] is (observation["variant"] != "ORIGINAL")
    pam_v2_manifest = json.loads(
        (ROOT / "docs/evidence/kmedoids-pam-real-v2/manifest.json").read_text())
    assert pam_v2_manifest["audit_status"] == "superseded_for_exact_upstream_tie_order_conformance"
    pam_v2_payload = json.loads((ROOT / pam_v2_manifest["result_path"]).read_text())
    output_hashes = lambda payload: {
        (record["dataset_id"], record["seed"], observation["variant"]): observation["output_sha256"]
        for record in payload["records"] for observation in record["observations"]
    }
    assert output_hashes(pam_v2_payload) == output_hashes(pam_payload)
    rows = []
    for (identifier, domain, family, name, reference, applicability, rationale,
         condition, pilot_name) in METHODS:
        pilot = pilot_name is not None
        applicability_record = {
            "class": applicability,
            "rationale": rationale,
            "input_condition": condition,
        }
        rows.append({
            "algorithm_id": identifier,
            "domain": domain,
            "task_family": family,
            "algorithm": name,
            "original_reference": reference,
            "reference_status": ("executed_in_synthetic_pilot" if pilot
                                 else "catalogued_not_yet_implemented_or_pinned"),
            "reference_fidelity": ("named_original_branch; synthetic pilot only" if pilot
                                   else "contract only; implementation and version pin required"),
            "adapter_status": ("synthetic_pilot_v1" if pilot else "planned"),
            "pilot_experiment": PILOT_EXPERIMENT if pilot else None,
            "pilot_method": pilot_name,
            "variants": {
                "ORIGINAL": {"class": "reference", "status": "pilot_executed" if pilot else "planned"},
                "LM5": applicability_record,
                "LM10": {**applicability_record},
                "MOM5": {"class": "control" if applicability != "not_applicable" else "not_applicable",
                         "rationale": "ordinary raw-moment analogue; fit on training data only" if applicability != "not_applicable" else rationale},
                "MOM10": {"class": "control" if applicability != "not_applicable" else "not_applicable",
                          "rationale": "ordinary raw-moment analogue; fit on training data only" if applicability != "not_applicable" else rationale},
                "NAIVE": {"class": "control" if applicability != "not_applicable" else "not_applicable",
                          "rationale": "declared naive statistic replacement/feature power control" if applicability != "not_applicable" else rationale},
            },
            "evidence_status": "synthetic_3_seed_pilot" if pilot else "not_run",
            "limitations": (["synthetic data only", "three seeds", "not confirmatory"] if pilot else
                            ["adapter absent", "dependency and version not pinned", "no empirical result"]),
        })
    for row in rows:
        protocol_method = next((method for method, identifier in PROTOCOL_ALGORITHM_IDS.items()
                                if identifier == row["algorithm_id"]), None)
        if protocol_method is None:
            continue
        row["shared_protocol_v2"] = {
            "experiment_id": protocol_manifest["experiment_id"],
            "method": protocol_method,
            "status": "synthetic_pilot_executed",
            "seed_count": protocol_manifest["seed_count"],
            "variant_observation_count": 18,
            "manifest_sha256": hashlib.sha256(protocol_manifest_path.read_bytes()).hexdigest(),
        }
        if row["adapter_status"] == "planned":
            row["adapter_status"] = "synthetic_pilot_v2_protocol"
            row["evidence_status"] = "synthetic_3_seed_pilot"
            row["reference_status"] = "executed_in_synthetic_pilot"
            row["reference_fidelity"] = "named_original_branch; synthetic pilot only"
    real_manifest_sha = hashlib.sha256(real_manifest_path.read_bytes()).hexdigest()
    for row in rows:
        method = next((name for name, identifier in REAL_DATA_ALGORITHM_IDS.items()
                       if identifier == row["algorithm_id"]), None)
        if method is None:
            continue
        row["real_data_v2"] = {
            "experiment_id": real_manifest["experiment_id"],
            "method": method,
            "status": "exploratory_two_dataset_pilot_executed",
            "dataset_ids": sorted(real_payload["datasets"]),
            "seed_count": real_manifest["seed_count"],
            "variant_observation_count": 36,
            "manifest_sha256": real_manifest_sha,
            "adapter_source_sha256": real_manifest["adapter_source_sha256"],
            "variant_applicability": {
                item["variant"]: item["applicability"]
                for item in next(record for record in real_payload["records"]
                                 if record["method"] == method)["observations"]
            },
            "fastica_nonconvergence_observations": sum(
                observation.get("metrics", {}).get("converged") is False
                for record in real_payload["records"] if record["method"] == method
                for observation in record["observations"]
            ),
            "mlp_iteration_limit_observations": sum(
                observation.get("metrics", {}).get("hit_iteration_limit") is True
                for record in real_payload["records"] if record["method"] == method
                for observation in record["observations"]
            ),
        }
        row["limitations"] = list(dict.fromkeys(row["limitations"] + [
            "only two small datasets for the real-data pilot",
            "three seeds; no hyperparameter search or confirmatory inference",
            "generic pooled higher-order features or fixed density wrapper",
            "FastICA non-convergence and MLP iteration limits are recorded per observation",
        ]))
    gmm_row = next(row for row in rows if row["algorithm_id"] == GMM_REAL_DATA_ALGORITHM_ID)
    gmm_row["adapter_status"] = "real_data_pilot_v1"
    gmm_row["reference_status"] = "named_sklearn_reference_executed_on_two_real_datasets"
    gmm_row["reference_fidelity"] = "sklearn GaussianMixture full-covariance reference with fixed three-restart configuration"
    gmm_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot"
    gmm_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    gmm_row["limitations"] = [
        "only Wine and Optdigits, three seeds per dataset",
        "no hyperparameter search or confirmatory inference",
        "one-class count is supplied as a predeclared task setting",
    ]
    gmm_row["gmm_real_v1"] = {
        "experiment_id": gmm_manifest["experiment_id"],
        "status": "exploratory_two_dataset_pilot_executed",
        "dataset_ids": sorted(gmm_payload["datasets"]),
        "seed_count": gmm_manifest["seed_count"],
        "variant_observation_count": gmm_manifest["variant_observation_count"],
        "manifest_sha256": hashlib.sha256(gmm_manifest_path.read_bytes()).hexdigest(),
        "adapter_source_sha256": gmm_manifest["adapter_source_sha256"],
        "nonconverged_observations": sum(
            observation.get("metrics", {}).get("converged") is False
            for record in gmm_payload["records"] for observation in record["observations"]
        ),
        "variant_applicability": {
            item["variant"]: item["applicability"]
            for item in gmm_payload["records"][0]["observations"]
        },
    }
    river_manifest_sha = hashlib.sha256(river_manifest_path.read_bytes()).hexdigest()
    for method, identifier in RIVER_CHANGE_ALGORITHM_IDS.items():
        row = next(item for item in rows if item["algorithm_id"] == identifier)
        method_records = [record for record in river_payload["records"]
                          if record["method"] == method]
        nonconverged = sum(
            observation.get("metrics", {}).get("converged") is False
            for record in method_records for observation in record["observations"]
        )
        row["adapter_status"] = "controlled_synthetic_pilot_v1"
        row["reference_status"] = "river_reference_executed_on_controlled_stream"
        row["reference_fidelity"] = f"River {river_payload['river']} {method} reference; score adapter is synthetic and exploratory"
        row["evidence_status"] = "controlled_equal_mean_variance_shape_shift_pilot"
        row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
        row["river_change_v1"] = {
            "experiment_id": river_manifest["experiment_id"],
            "status": "controlled_synthetic_three_seed_pilot_executed",
            "method": method,
            "reference_version": river_payload["river"],
            "seed_count": river_manifest["seed_count"],
            "variant_observation_count": 18,
            "manifest_sha256": river_manifest_sha,
            "adapter_source_sha256": river_manifest["adapter_source_sha256"],
            "nonconverged_observations": nonconverged,
            "variant_applicability": {
                item["variant"]: item["applicability"]
                for item in method_records[0]["observations"]
            },
        }
        row["limitations"] = list(dict.fromkeys(row["limitations"] + [
            "one synthetic equal-mean/equal-variance skew shift only",
            "three seeds; detector parameters not matched by false-alarm calibration",
            "no downstream adaptation utility or real time-series evidence",
        ]))
    nab_manifest_sha = hashlib.sha256(nab_manifest_path.read_bytes()).hexdigest()
    for method, identifier in NAB_REAL_SERIES_ALGORITHM_IDS.items():
        row = next(item for item in rows if item["algorithm_id"] == identifier)
        method_records = [record for record in nab_payload["records"]
                          if record["method"] == method]
        assert len(method_records) == 2
        row["adapter_status"] = "pinned_real_series_anomaly_window_pilot_v1"
        row["reference_status"] = "River_reference_executed_on_two_pinned_NAB_series"
        row["reference_fidelity"] = (
            f"River {nab_payload['river']} {method}; detector unchanged, score adapter replaces mean discrepancy"
        )
        row["evidence_status"] = "exploratory_two_series_anomaly_window_pilot"
        row["nab_real_series_v1"] = {
            "experiment_id": nab_manifest["experiment_id"],
            "status": nab_manifest["status"],
            "method": method,
            "dataset_ids": sorted(nab_payload["datasets"]),
            "seed_count": nab_manifest["seed_count"],
            "seed_semantics": "deterministic ledger ID, not independent random replication",
            "variant_observation_count": 12,
            "manifest_sha256": nab_manifest_sha,
            "adapter_source_sha256": nab_manifest["adapter_source_sha256"],
            "annotation_semantics": "NAB anomaly windows, not verified process-change labels",
            "metrics": ["event_recall", "mean_delay_from_window_start_minutes",
                         "false_alarms_per_1000_evaluation_blocks",
                         "calibration_false_alarm_rate", "coverage"],
            "threshold_calibration": "normal pre-event prefix, fixed grid, at most one calibration alarm",
        }
        row["limitations"] = list(dict.fromkeys(row["limitations"] + [
            "only two narrow NAB realKnownCause series and six annotated events",
            "anomaly windows are not verified process-change ground truth",
            "one deterministic temporal split and no downstream adaptation utility",
            "high-order block L-moments are noisy at block size 24",
        ]))
    real_v3_manifest_sha = hashlib.sha256(real_v3_manifest_path.read_bytes()).hexdigest()
    for method, identifier in REAL_DATA_V3_ALGORITHM_IDS.items():
        row = next(item for item in rows if item["algorithm_id"] == identifier)
        method_records = [record for record in real_v3_payload["records"]
                          if record["method"] == method]
        assert len(method_records) == 6
        row["adapter_status"] = "real_data_pilot_v3"
        row["reference_status"] = "named_sklearn_reference_executed_on_two_real_datasets"
        row["reference_fidelity"] = "scikit-learn reference with fixed estimator settings and held-out predict"
        row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot"
        row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
        row["real_data_v3"] = {
            "experiment_id": real_v3_manifest["experiment_id"],
            "status": "exploratory_two_dataset_pilot_executed",
            "method": method,
            "dataset_ids": sorted(real_v3_payload["datasets"]),
            "seed_count": real_v3_manifest["seed_count"],
            "variant_observation_count": 36,
            "manifest_sha256": real_v3_manifest_sha,
            "adapter_source_sha256": real_v3_manifest["adapter_source_sha256"],
            "variant_applicability": {
                item["variant"]: item["applicability"]
                for item in method_records[0]["observations"]
            },
        }
        row["limitations"] = list(dict.fromkeys(row["limitations"] + [
            "only Wine and Optdigits with three seeds per dataset",
            "known class count used as the clustering count; held-out labels used only for ARI",
            "no hyperparameter search or confirmatory inference",
            "feature augmentation changes Euclidean geometry by design",
        ]))
    cluster_report_manifest_sha = hashlib.sha256(cluster_report_manifest_path.read_bytes()).hexdigest()
    for method, identifier in CLUSTER_REPORT_ALGORITHM_IDS.items():
        row = next(item for item in rows if item["algorithm_id"] == identifier)
        row["clustering_discovery_reporting_v1"] = {
            "experiment_id": cluster_report_manifest["experiment_id"],
            "status": "four_reference_complete_discovery_metrics_executed",
            "method": method,
            "dataset_ids": sorted(cluster_report_payload["datasets"]),
            "seed_count": cluster_report_manifest["seed_count"],
            "variant_observation_count": 36,
            "manifest_sha256": cluster_report_manifest_sha,
            "required_metrics": ["coverage", "full_mapped_accuracy",
                                 "covered_mapped_accuracy", "ari", "nmi"],
            "prequential_status": "not_applicable_static_batch",
            "mapping_protocol": "evaluation_set_hungarian_posthoc",
            "configuration_comparable": True,
            "all_variant_cells_executed": True,
        }
    agglomerative_row = next(row for row in rows if row["algorithm_id"] == "CL-04")
    agglomerative_manifest_sha = hashlib.sha256(agglomerative_manifest_path.read_bytes()).hexdigest()
    agglomerative_row["adapter_status"] = "transductive_real_data_pilot_v1"
    agglomerative_row["reference_status"] = "named_sklearn_ward_reference_executed_on_two_real_datasets"
    agglomerative_row["reference_fidelity"] = (
        "sklearn Ward Euclidean agglomerative clustering; complete unlabeled clustering sample; "
        "transductive batch evaluation"
    )
    agglomerative_row["evidence_status"] = "two_dataset_three_seed_transductive_exploratory_pilot"
    agglomerative_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    agglomerative_row["agglomerative_realdata_v1"] = {
        "experiment_id": agglomerative_manifest["experiment_id"],
        "status": agglomerative_manifest["status"],
        "dataset_ids": sorted(agglomerative_payload["datasets"]),
        "seed_count": agglomerative_manifest["seed_count"],
        "variant_observation_count": agglomerative_manifest["variant_observation_count"],
        "manifest_sha256": agglomerative_manifest_sha,
        "adapter_source_sha256": agglomerative_manifest["adapter_source_sha256"],
        "evaluation_scope": "transductive batch clustering; same unlabeled rows clustered and scored",
        "prequential_status": "not_applicable_static_batch",
    }
    agglomerative_row["limitations"] = list(dict.fromkeys(agglomerative_row["limitations"] + [
        "Ward has no inductive predict operation; this pilot evaluates transductive clustering on the fitted sample",
        "two datasets and three seeds; known cluster count supplied; no confirmatory inference",
        "L-moment variants augment feature geometry rather than replace Ward's minimum-variance objective",
    ]))
    anomaly_manifest_sha = hashlib.sha256(anomaly_manifest_path.read_bytes()).hexdigest()
    for method, identifier in NORMAL_ONLY_ANOMALY_IDS.items():
        row = next(item for item in rows if item["algorithm_id"] == identifier)
        method_records = [record for record in anomaly_payload["records"]
                          if record["method"] == method]
        row["adapter_status"] = "normal_only_real_data_pilot_v2"
        row["reference_status"] = "named_sklearn_novelty_reference_executed_on_two_real_datasets"
        row["reference_fidelity"] = "scikit-learn novelty estimator fitted only on protocol-selected normal training features"
        row["evidence_status"] = "two_dataset_three_seed_normal_only_exploratory_pilot"
        row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
        warning_count = sum(
            observation.get("metrics", {}).get("warning_count", 0) > 0
            for record in method_records for observation in record["observations"]
        )
        row["normal_only_anomaly_v2"] = {
            "experiment_id": anomaly_manifest["experiment_id"],
            "status": "warning_audited_normal_only_real_data_pilot",
            "method": method,
            "dataset_ids": sorted(anomaly_payload["datasets"]),
            "seed_count": anomaly_manifest["seed_count"],
            "variant_observation_count": 36,
            "manifest_sha256": anomaly_manifest_sha,
            "adapter_source_sha256": anomaly_manifest["adapter_source_sha256"],
            "normal_only_training": True,
            "warning_bearing_observations": warning_count,
            "metrics": ["roc_auc", "average_precision", "coverage"],
            "variant_applicability": {
                item["variant"]: item["applicability"]
                for item in method_records[0]["observations"]
            },
        }
        row["limitations"] = list(dict.fromkeys(row["limitations"] + [
            "anomaly target is a predeclared dataset class, not natural anomaly ground truth",
            "three seeds; no hyperparameter or false-positive calibration",
            "normal training subset is selected by the predeclared class label at protocol construction; detector receives features only",
            "generic pooled higher-order augmentation is not a canonical estimator adaptation",
        ]))
    pam_manifest_sha = hashlib.sha256(pam_manifest_path.read_bytes()).hexdigest()
    pam_row = next(item for item in rows if item["algorithm_id"] == PAM_REAL_DATA_ALGORITHM_ID)
    pam_row["adapter_status"] = "real_data_pam_pilot_v3"
    pam_row["reference_status"] = "custom_PAM_BUILD_SWAP_implementation_executed"
    pam_row["reference_fidelity"] = (
        "Kaufman-Rousseeuw PAM BUILD and exhaustive improving SWAP procedure with "
        "scikit-learn-extra upstream tie order; custom implementation, not original software reproduction"
    )
    pam_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot"
    pam_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    pam_row["pam_real_v3"] = {
        "experiment_id": pam_manifest["experiment_id"],
        "status": pam_manifest["status"],
        "dataset_ids": sorted(pam_payload["datasets"]),
        "seed_count": pam_manifest["seed_count"],
        "variant_observation_count": pam_manifest["variant_observation_count"],
        "manifest_sha256": pam_manifest_sha,
        "adapter_source_sha256": pam_manifest["adapter_source_sha256"],
        "reference_citation": "Kaufman and Rousseeuw (1990), Finding Groups in Data, chapter 2, doi:10.1002/9780470316801.ch2",
        "upstream_reference_source": "https://github.com/scikit-learn-contrib/scikit-learn-extra/blob/da55e27dbbc4c028874ab4f1e1057bd073480ba1/sklearn_extra/cluster/_k_medoids_helper.pyx",
        "upstream_source_revision": "da55e27dbbc4c028874ab4f1e1057bd073480ba1",
        "direct_upstream_package_execution": False,
        "conformance_check": "definition-level BUILD/SWAP reference tests; all 36 paired v2/v3 output hashes match",
        "metrics": ["heldout_ari", "coverage", "medoid_objective", "swap_count", "converged"],
        "limitations": [
            "small two-dataset pilot; known K and held-out labels used only by the scorer",
            "full distance matrix limits sample scale",
            "feature augmentations alter Euclidean geometry and do not replace PAM's objective",
            "custom method implementation; not a reproduction of the original PAM software",
            "upstream package could not be directly executed in this environment",
            "wall-clock runtime and peak process memory were not captured",
        ],
    }
    clara_manifest_sha = hashlib.sha256(clara_manifest_path.read_bytes()).hexdigest()
    clara_row = next(item for item in rows if item["algorithm_id"] == CLARA_REAL_DATA_ALGORITHM_ID)
    clara_row["adapter_status"] = "real_data_clara_pilot_v1"
    clara_row["reference_status"] = "custom_CLARA_sampled_PAM_implementation_executed"
    clara_row["reference_fidelity"] = (
        "Repeated deterministic PAM samples with candidate selection by full-training-set cost; "
        "custom implementation, not original software reproduction"
    )
    clara_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot"
    clara_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    clara_row["clara_real_v1"] = {
        "experiment_id": clara_manifest["experiment_id"],
        "status": clara_manifest["status"],
        "dataset_ids": sorted(clara_payload["datasets"]),
        "seed_count": clara_manifest["seed_count"],
        "variant_observation_count": clara_manifest["variant_observation_count"],
        "manifest_sha256": clara_manifest_sha,
        "adapter_source_sha256": clara_manifest["adapter_source_sha256"],
        "sample_count": 5,
        "metrics": ["heldout_ari", "coverage", "medoid_objective", "sample_size", "converged"],
        "variant_applicability": {
            item["variant"]: item["applicability"] for item in clara_payload["records"][0]["observations"]
        },
    }
    clara_row["limitations"] = list(dict.fromkeys(clara_row["limitations"] + [
        "only Wine and Optdigits with three split seeds",
        "five deterministic samples per fit; no sample-count or cluster-count tuning",
        "custom CLARA/PAM implementation, not direct upstream package execution",
        "feature augmentation changes Euclidean geometry by design",
        "exploratory results only; no confirmatory inference",
    ]))
    clarans_manifest_sha = hashlib.sha256(clarans_manifest_path.read_bytes()).hexdigest()
    clarans_row = next(item for item in rows if item["algorithm_id"] == CLARANS_REAL_DATA_ALGORITHM_ID)
    clarans_row["adapter_status"] = "real_data_clarans_pilot_v1"
    clarans_row["reference_status"] = "custom_CLARANS_randomized_medoid_search_executed"
    clarans_row["reference_fidelity"] = (
        "Ng-Han randomized one-medoid/one-nonmedoid neighborhood search with two local minima; "
        "custom implementation, not original software reproduction"
    )
    clarans_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot"
    clarans_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    clarans_row["clarans_real_v1"] = {
        "experiment_id": clarans_manifest["experiment_id"],
        "status": clarans_manifest["status"],
        "dataset_ids": sorted(clarans_payload["datasets"]),
        "seed_count": clarans_manifest["seed_count"],
        "variant_observation_count": clarans_manifest["variant_observation_count"],
        "manifest_sha256": clarans_manifest_sha,
        "adapter_source_sha256": clarans_manifest["adapter_source_sha256"],
        "num_local": 2,
        "max_neighbors": 250,
        "metrics": ["heldout_ari", "coverage", "medoid_objective", "neighbors_examined", "local_minima"],
        "variant_applicability": {
            item["variant"]: item["applicability"] for item in clarans_payload["records"][0]["observations"]
        },
    }
    clarans_row["limitations"] = list(dict.fromkeys(clarans_row["limitations"] + [
        "only Wine and Optdigits with three split seeds",
        "two local minima and 250-neighbor cap; no parameter tuning",
        "custom CLARANS implementation, not direct upstream package execution",
        "feature augmentation changes Euclidean geometry by design",
        "exploratory results only; no confirmatory inference",
    ]))
    fcm_manifest_sha = hashlib.sha256(fcm_manifest_path.read_bytes()).hexdigest()
    fcm_row = next(item for item in rows if item["algorithm_id"] == FUZZY_CMEANS_REAL_DATA_ALGORITHM_ID)
    fcm_row["adapter_status"] = "real_data_fuzzy_cmeans_pilot_v1"
    fcm_row["reference_status"] = "custom_fuzzy_cmeans_objective_implementation_executed"
    fcm_row["reference_fidelity"] = (
        "Bezdek-style fuzzy squared-error objective with alternating weighted-centroid and membership updates; "
        "custom implementation, not an original software reproduction"
    )
    fcm_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot_with_optdigits_degeneracy"
    fcm_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    fcm_row["fuzzy_cmeans_real_v1"] = {
        "experiment_id": fcm_manifest["experiment_id"],
        "status": fcm_manifest["status"],
        "dataset_ids": sorted(fcm_payload["datasets"]),
        "seed_count": fcm_manifest["seed_count"],
        "variant_observation_count": fcm_manifest["variant_observation_count"],
        "manifest_sha256": fcm_manifest_sha,
        "adapter_source_sha256": fcm_manifest["adapter_source_sha256"],
        "fuzzifier": 2.0,
        "discovery_metrics": ["coverage", "full_mapped_accuracy", "covered_mapped_accuracy", "ari", "nmi"],
        "prequential_status": "not_applicable_static_batch",
        "configuration_comparable": True,
        "derived_quality_audit": fcm_manifest["derived_quality_audit"],
        "failed_attempts_preserved": len(fcm_manifest["attempt_history"]),
        "variant_applicability": {
            item["variant"]: item["applicability"] for item in fcm_payload["records"][0]["observations"]
        },
    }
    fcm_row["limitations"] = list(dict.fromkeys(fcm_row["limitations"] + [
        "only Wine and Optdigits with three splits and one initialization",
        "all Optdigits variants converged to near-uniform memberships and did not produce a meaningful ten-cluster partition",
        "the mixed Wine results are descriptive and not confirmatory",
        "custom implementation of the standard objective, not direct upstream package execution",
        "feature augmentation changes Euclidean geometry by design",
    ]))
    fcm_multi_manifest_sha = hashlib.sha256(fcm_multi_manifest_path.read_bytes()).hexdigest()
    fcm_row["fuzzy_cmeans_multistart_real_v1"] = {
        "experiment_id": fcm_multi_manifest["experiment_id"],
        "status": fcm_multi_manifest["status"],
        "source_revision": fcm_multi_manifest["source_revision"],
        "dataset_ids": sorted(fcm_multi_payload["datasets"]),
        "seed_count": fcm_multi_manifest["seed_count"],
        "variant_observation_count": fcm_multi_manifest["variant_observation_count"],
        "manifest_sha256": fcm_multi_manifest_sha,
        "adapter_source_sha256": fcm_multi_manifest["adapter_source_sha256"],
        "selection_protocol": fcm_multi_manifest["selection_protocol"],
        "derived_quality_audit": fcm_multi_manifest["derived_quality_audit"],
    }
    fcm_pp_manifest_sha = hashlib.sha256(fcm_pp_manifest_path.read_bytes()).hexdigest()
    fcm_pp_row = next(item for item in rows if item["algorithm_id"] == FUZZY_CMEANS_PP_REAL_DATA_ALGORITHM_ID)
    fcm_pp_row["adapter_status"] = "real_data_fuzzy_cmeans_pp_pilot_v1"
    fcm_pp_row["reference_status"] = "custom_kmeans_pp_seeded_fuzzy_cmeans_executed"
    fcm_pp_row["reference_fidelity"] = (
        "K-means++ observation seeding followed by standard fuzzy membership and weighted-centroid updates; "
        "custom implementation informed by Stetco et al. (2015)"
    )
    fcm_pp_row["evidence_status"] = "two_dataset_three_seed_exploratory_pilot_with_optdigits_degeneracy"
    fcm_pp_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    fcm_pp_row["fuzzy_cmeans_pp_real_v1"] = {
        "experiment_id": fcm_pp_manifest["experiment_id"],
        "status": fcm_pp_manifest["status"],
        "source_revision": fcm_pp_manifest["source_revision"],
        "dataset_ids": sorted(fcm_pp_payload["datasets"]),
        "seed_count": fcm_pp_manifest["seed_count"],
        "variant_observation_count": fcm_pp_manifest["variant_observation_count"],
        "manifest_sha256": fcm_pp_manifest_sha,
        "adapter_source_sha256": fcm_pp_manifest["adapter_source_sha256"],
        "initialization": "K-means++ sample seeding then standard FCM membership update",
        "prior_art_citation": "Stetco, Zeng, and Keane (2015), doi:10.1016/j.eswa.2015.05.014",
        "derived_quality_audit": fcm_pp_manifest["derived_quality_audit"],
    }
    fcm_pp_row["limitations"] = list(dict.fromkeys(fcm_pp_row["limitations"] + [
        "only Wine and Optdigits with three splits and one K-means++ initialization",
        "all Optdigits variants still converged to near-uniform memberships and did not yield a meaningful ten-cluster partition",
        "custom implementation follows the published initialization idea but is not the authors' software reproduction",
        "the matched LM and MOM feature geometry changes the distance space",
        "exploratory outcomes only; no confirmatory inference",
    ]))
    dbscan_manifest_sha = hashlib.sha256(dbscan_manifest_path.read_bytes()).hexdigest()
    dbscan_row = next(item for item in rows if item["algorithm_id"] == DBSCAN_REAL_DATA_ALGORITHM_ID)
    dbscan_row["adapter_status"] = "real_data_dbscan_pilot_v2_mixed"
    dbscan_row["reference_status"] = "sklearn_DBSCAN_training_reference_executed"
    dbscan_row["reference_fidelity"] = (
        "sklearn.cluster.DBSCAN fit on training features; held-out assignments use an explicit nearest-core extension"
    )
    dbscan_row["evidence_status"] = "two_dataset_three_seed_pilot_all_single_cluster_negative_result"
    dbscan_row["variants"]["ORIGINAL"]["status"] = "pilot_executed"
    dbscan_row["dbscan_real_v1"] = {
        "experiment_id": dbscan_manifest["experiment_id"],
        "status": dbscan_manifest["status"],
        "source_revision": dbscan_manifest["source_revision"],
        "dataset_ids": sorted(dbscan_payload["datasets"]),
        "seed_count": dbscan_manifest["seed_count"],
        "variant_observation_count": dbscan_manifest["variant_observation_count"],
        "manifest_sha256": dbscan_manifest_sha,
        "adapter_source_sha256": dbscan_manifest["adapter_source_sha256"],
        "epsilon_policy": "training-only 90th percentile distance to the fifth nearest sample",
        "heldout_assignment": "nearest fitted core point within epsilon, otherwise abstain",
        "derived_quality_audit": dbscan_manifest["derived_quality_audit"],
    }
    dbscan_row["limitations"] = list(dict.fromkeys(dbscan_row["limitations"] + [
        "q90 fifth-neighbor epsilon calibration yielded exactly one training cluster in all 36 cells",
        "held-out ARI and NMI were zero for all 36 cells despite nonzero coverage",
        "nearest-core test assignment is a declared wrapper, not part of sklearn DBSCAN",
        "only two datasets and three split seeds; exploratory negative result",
    ]))
    dbscan_v2_manifest_sha = hashlib.sha256(dbscan_v2_manifest_path.read_bytes()).hexdigest()
    dbscan_row["dbscan_real_v2"] = {
        "experiment_id": dbscan_v2_manifest["experiment_id"],
        "status": dbscan_v2_manifest["status"],
        "source_revision": dbscan_v2_manifest["source_revision"],
        "dataset_ids": sorted(dbscan_v2_payload["datasets"]),
        "seed_count": dbscan_v2_manifest["seed_count"],
        "variant_observation_count": dbscan_v2_manifest["variant_observation_count"],
        "manifest_sha256": dbscan_v2_manifest_sha,
        "adapter_source_sha256": dbscan_v2_manifest["adapter_source_sha256"],
        "selection_objective": "training-only silhouette among non-noise points multiplied by training coverage across nine fixed k-distance quantiles",
        "derived_quality_audit": dbscan_v2_manifest["derived_quality_audit"],
    }
    dbscan_row["limitations"] = list(dict.fromkeys(dbscan_row["limitations"] + [
        "v2 selection criterion is unsupervised but does not target semantic labels",
        "v2 outcomes remain mixed and dataset-dependent with only three splits",
        "LM5 exactly matches ORIGINAL on the recorded Optdigits split metrics; LM10 trades higher ARI for lower coverage/full mapped accuracy",
        "ORIGINAL has higher Wine ARI/NMI than LM5/LM10 in v2",
    ]))
    ids = [r["algorithm_id"] for r in rows]
    assert len(rows) >= 45 and len(ids) == len(set(ids))
    assert all(r["variants"]["LM5"]["class"] in CLASSES for r in rows)
    return {
        "schema": 1,
        "catalog_id": "cross_domain_algorithm_catalog_v1",
        "scope": "bounded first-pass candidate catalog; not an exhaustive enumeration of all ML methods",
        "pilot_source_revision": pilot_manifest["source_commit"],
        "pilot_manifest_sha256": hashlib.sha256(
            (ROOT / "docs/evidence/cross-family-lm-v1/manifest.json").read_bytes()).hexdigest(),
        "candidate_algorithm_count": len(rows),
        "domain_count": len({r["domain"] for r in rows}),
        "domains": sorted({r["domain"] for r in rows}),
        "shared_protocol_source_revision": protocol_manifest["source_revision"],
        "shared_protocol_result_sha256": protocol_manifest["result_sha256"],
        "real_data_protocol_source_revision": real_manifest["source_revision"],
        "real_data_protocol_result_sha256": real_manifest["result_sha256"],
        "gmm_real_data_source_revision": gmm_manifest["source_revision"],
        "gmm_real_data_result_sha256": gmm_manifest["result_sha256"],
        "river_change_source_revision": river_manifest["source_revision"],
        "river_change_result_sha256": river_manifest["result_sha256"],
        "nab_real_series_source_revision": nab_manifest["source_revision"],
        "nab_real_series_result_sha256": nab_manifest["result_sha256"],
        "real_data_v3_source_revision": real_v3_manifest["source_revision"],
        "real_data_v3_result_sha256": real_v3_manifest["result_sha256"],
        "clustering_discovery_reporting_source_revision": cluster_report_manifest["source_revision"],
        "clustering_discovery_reporting_result_sha256": cluster_report_manifest["result_sha256"],
        "agglomerative_realdata_source_revision": agglomerative_manifest["source_revision"],
        "agglomerative_realdata_result_sha256": agglomerative_manifest["result_sha256"],
        "normal_only_anomaly_source_revision": anomaly_manifest["source_revision"],
        "normal_only_anomaly_result_sha256": anomaly_manifest["result_sha256"],
        "kmedoids_pam_source_revision": pam_manifest["source_revision"],
        "kmedoids_pam_result_sha256": pam_manifest["result_sha256"],
        "clara_source_revision": clara_manifest["source_revision"],
        "clara_result_sha256": clara_manifest["result_sha256"],
        "clarans_source_revision": clarans_manifest["source_revision"],
        "clarans_result_sha256": clarans_manifest["result_sha256"],
        "fuzzy_cmeans_source_revision": fcm_manifest["source_revision"],
        "fuzzy_cmeans_result_sha256": fcm_manifest["result_sha256"],
        "fuzzy_cmeans_multistart_source_revision": fcm_multi_manifest["source_revision"],
        "fuzzy_cmeans_multistart_result_sha256": fcm_multi_manifest["result_sha256"],
        "fuzzy_cmeans_pp_source_revision": fcm_pp_manifest["source_revision"],
        "fuzzy_cmeans_pp_result_sha256": fcm_pp_manifest["result_sha256"],
        "dbscan_real_data_source_revision": dbscan_manifest["source_revision"],
        "dbscan_real_data_result_sha256": dbscan_manifest["result_sha256"],
        "dbscan_real_data_v2_source_revision": dbscan_v2_manifest["source_revision"],
        "dbscan_real_data_v2_result_sha256": dbscan_v2_manifest["result_sha256"],
        "applicability_classes": sorted(CLASSES),
        "control_policy": {
            "MOM5_MOM10": "ordinary power-moment analogues; train-fitted, separately reported controls",
            "NAIVE": "declared naive moment replacement or power-feature control; method-specific rationale required",
            "not_applicable": "record the reason and input condition; do not force a moment variant",
        },
        "implementation_summary": {
            "pilot_adapters": sum(r["adapter_status"] == "synthetic_pilot_v1" for r in rows),
            "planned_adapters": sum(r["adapter_status"] == "planned" for r in rows),
            "shared_protocol_adapters": sum("shared_protocol_v2" in r for r in rows),
            "shared_protocol_variant_observations": protocol_manifest["variant_observation_count"],
            "real_data_protocol_adapters": len(REAL_DATA_ALGORITHM_IDS),
            "real_data_protocol_datasets": real_manifest["dataset_count"],
            "real_data_protocol_variant_observations": real_manifest["variant_observation_count"],
            "gmm_real_data_adapters": 1,
            "gmm_real_data_variant_observations": gmm_manifest["variant_observation_count"],
            "river_change_detection_adapters": len(RIVER_CHANGE_ALGORITHM_IDS),
            "river_change_detection_variant_observations": river_manifest["variant_observation_count"],
            "nab_real_series_change_detection_adapters": len(NAB_REAL_SERIES_ALGORITHM_IDS),
            "nab_real_series_variant_observations": nab_manifest["variant_observation_count"],
            "real_data_v3_adapters": len(REAL_DATA_V3_ALGORITHM_IDS),
            "real_data_v3_variant_observations": real_v3_manifest["variant_observation_count"],
            "clustering_discovery_reporting_adapters": len(CLUSTER_REPORT_ALGORITHM_IDS),
            "clustering_discovery_reporting_variant_observations": cluster_report_manifest["variant_observation_count"],
            "agglomerative_realdata_adapters": 1,
            "agglomerative_realdata_variant_observations": agglomerative_manifest["variant_observation_count"],
            "normal_only_anomaly_adapters": len(NORMAL_ONLY_ANOMALY_IDS),
            "normal_only_anomaly_variant_observations": anomaly_manifest["variant_observation_count"],
            "kmedoids_pam_adapters": 1,
            "kmedoids_pam_variant_observations": pam_manifest["variant_observation_count"],
            "clara_adapters": 1,
            "clara_variant_observations": clara_manifest["variant_observation_count"],
            "clarans_adapters": 1,
            "clarans_variant_observations": clarans_manifest["variant_observation_count"],
            "fuzzy_cmeans_adapters": 1,
            "fuzzy_cmeans_variant_observations": fcm_manifest["variant_observation_count"],
            "fuzzy_cmeans_multistart_variant_observations": fcm_multi_manifest["variant_observation_count"],
            "fuzzy_cmeans_pp_variant_observations": fcm_pp_manifest["variant_observation_count"],
            "dbscan_real_data_adapters": 1,
            "dbscan_real_data_variant_observations": dbscan_manifest["variant_observation_count"],
            "dbscan_real_data_v2_variant_observations": dbscan_v2_manifest["variant_observation_count"],
            "pilot_scope": "9 legacy methods in cross-family-lm-v1; 8 methods in shared-protocol v2; both synthetic and non-confirmatory",
            "shared_protocol_manifest_sha256": hashlib.sha256(protocol_manifest_path.read_bytes()).hexdigest(),
            "real_data_protocol_manifest_sha256": real_manifest_sha,
            "gmm_real_data_manifest_sha256": hashlib.sha256(gmm_manifest_path.read_bytes()).hexdigest(),
            "river_change_manifest_sha256": river_manifest_sha,
            "nab_real_series_manifest_sha256": nab_manifest_sha,
            "real_data_v3_manifest_sha256": real_v3_manifest_sha,
            "clustering_discovery_reporting_manifest_sha256": cluster_report_manifest_sha,
            "agglomerative_realdata_manifest_sha256": agglomerative_manifest_sha,
            "normal_only_anomaly_manifest_sha256": anomaly_manifest_sha,
            "kmedoids_pam_manifest_sha256": pam_manifest_sha,
            "clara_manifest_sha256": clara_manifest_sha,
            "clarans_manifest_sha256": clarans_manifest_sha,
            "fuzzy_cmeans_manifest_sha256": fcm_manifest_sha,
            "fuzzy_cmeans_multistart_manifest_sha256": fcm_multi_manifest_sha,
            "fuzzy_cmeans_pp_manifest_sha256": fcm_pp_manifest_sha,
            "dbscan_real_data_manifest_sha256": dbscan_manifest_sha,
            "dbscan_real_data_v2_manifest_sha256": dbscan_v2_manifest_sha,
            "not_claimed": ["broad reference reproduction", "general external-domain validation", "publication-level results"],
        },
        "algorithms": rows,
    }


def main() -> None:
    path = Path(__file__).with_name("cross_domain_algorithm_catalog_v1.json")
    payload = build_catalog()
    path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {payload['candidate_algorithm_count']} candidate algorithms across {payload['domain_count']} domains")


if __name__ == "__main__":
    main()
