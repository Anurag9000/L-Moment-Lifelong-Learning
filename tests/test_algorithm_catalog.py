import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_BUILDER = ROOT / "experiments/build_algorithm_catalog_v1.py"
_SPEC = importlib.util.spec_from_file_location("build_algorithm_catalog_v1", _BUILDER)
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)


def test_cross_domain_catalog_is_noninflated_and_regenerable():
    path = ROOT / "experiments/cross_domain_algorithm_catalog_v1.json"
    catalog = json.loads(path.read_text())
    assert catalog == builder.build_catalog()
    assert catalog["candidate_algorithm_count"] == len(catalog["algorithms"]) == 66
    assert catalog["domain_count"] == len(catalog["domains"]) == 10

    ids = [row["algorithm_id"] for row in catalog["algorithms"]]
    assert len(ids) == len(set(ids))
    pilot = [row for row in catalog["algorithms"]
             if row["pilot_experiment"] == builder.PILOT_EXPERIMENT]
    planned = [row for row in catalog["algorithms"] if row["adapter_status"] == "planned"]
    assert len(pilot) == 9
    assert len(planned) == 42
    assert all(row["evidence_status"] == "not_run" for row in planned)
    shared = [row for row in catalog["algorithms"] if "shared_protocol_v2" in row]
    assert len(shared) == 8
    protocol_only = [row for row in catalog["algorithms"]
                     if row["adapter_status"] == "synthetic_pilot_v2_protocol"]
    assert len(protocol_only) == 1
    real = [row for row in catalog["algorithms"] if "real_data_v2" in row]
    assert len(real) == 7
    assert all(row["real_data_v2"]["variant_observation_count"] == 36 for row in real)
    gmm = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-03")
    assert gmm["adapter_status"] == "real_data_pilot_v1"
    assert gmm["gmm_real_v1"]["variant_observation_count"] == 36
    assert gmm["gmm_real_v1"]["nonconverged_observations"] == 0
    assert catalog["implementation_summary"]["real_data_protocol_variant_observations"] == 252
    assert catalog["implementation_summary"]["gmm_real_data_variant_observations"] == 36
    river = [row for row in catalog["algorithms"] if "river_change_v1" in row]
    assert {row["algorithm"] for row in river} == {"Page-Hinkley", "ADWIN"}
    assert all(row["river_change_v1"]["variant_observation_count"] == 18 for row in river)
    assert catalog["implementation_summary"]["river_change_detection_variant_observations"] == 36
    nab = [row for row in catalog["algorithms"] if "nab_real_series_v1" in row]
    assert {row["algorithm"] for row in nab} == {"Page-Hinkley", "ADWIN"}
    assert all(row["nab_real_series_v1"]["variant_observation_count"] == 12 for row in nab)
    assert all(row["nab_real_series_v1"]["seed_semantics"].startswith("deterministic")
               for row in nab)
    assert catalog["implementation_summary"]["nab_real_series_variant_observations"] == 24
    pam = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-11")
    assert pam["algorithm"] == "K-medoids PAM"
    assert pam["adapter_status"] == "real_data_pam_pilot_v3"
    assert pam["pam_real_v3"]["variant_observation_count"] == 36
    assert pam["pam_real_v3"]["direct_upstream_package_execution"] is False
    assert "not original software reproduction" in pam["reference_fidelity"]
    clara = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-12")
    assert clara["algorithm"] == "CLARA"
    assert clara["adapter_status"] == "real_data_clara_pilot_v1"
    assert clara["clara_real_v1"]["variant_observation_count"] == 36
    clarans = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-13")
    assert clarans["algorithm"] == "CLARANS"
    assert clarans["adapter_status"] == "real_data_clarans_pilot_v1"
    assert clarans["clarans_real_v1"]["variant_observation_count"] == 36
    fcm = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-14")
    assert fcm["algorithm"] == "Fuzzy C-means"
    assert fcm["adapter_status"] == "real_data_fuzzy_cmeans_pilot_v1"
    assert fcm["fuzzy_cmeans_real_v1"]["variant_observation_count"] == 36
    assert fcm["fuzzy_cmeans_real_v1"]["prequential_status"] == "not_applicable_static_batch"
    assert fcm["fuzzy_cmeans_real_v1"]["derived_quality_audit"][
        "optdigits_all_variants_near_uniform_membership"] is True
    assert fcm["fuzzy_cmeans_multistart_real_v1"]["variant_observation_count"] == 36
    assert fcm["fuzzy_cmeans_multistart_real_v1"]["selection_protocol"][
        "initializations_per_cell"] == 5
    assert fcm["fuzzy_cmeans_multistart_real_v1"]["derived_quality_audit"][
        "optdigits_all_variants_near_uniform_membership"] is True
    fcm_pp = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-15")
    assert fcm_pp["algorithm"] == "Fuzzy C-means++"
    assert fcm_pp["adapter_status"] == "real_data_fuzzy_cmeans_pp_pilot_v1"
    assert fcm_pp["fuzzy_cmeans_pp_real_v1"]["variant_observation_count"] == 36
    assert fcm_pp["fuzzy_cmeans_pp_real_v1"]["derived_quality_audit"][
        "optdigits_all_variants_near_uniform_membership"] is True
    dbscan = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-06")
    assert dbscan["algorithm"] == "DBSCAN"
    assert dbscan["adapter_status"] == "real_data_dbscan_pilot_v2_mixed"
    assert dbscan["dbscan_real_v1"]["variant_observation_count"] == 36
    assert dbscan["dbscan_real_v1"]["derived_quality_audit"][
        "all_training_fits_single_cluster"] is True
    assert dbscan["dbscan_real_v2"]["variant_observation_count"] == 36
    assert dbscan["dbscan_real_v2"]["derived_quality_audit"][
        "nondegenerate_training_cluster_cells"] == 36
    real_v3 = [row for row in catalog["algorithms"] if "real_data_v3" in row]
    assert {row["algorithm"] for row in real_v3} == {"MiniBatchKMeans", "Birch"}
    assert all(row["real_data_v3"]["variant_observation_count"] == 36 for row in real_v3)
    assert catalog["implementation_summary"]["real_data_v3_variant_observations"] == 324
    discovery = [row for row in catalog["algorithms"]
                 if "clustering_discovery_reporting_v1" in row]
    assert {row["algorithm"] for row in discovery} == {
        "KMeans", "MiniBatchKMeans", "GaussianMixture", "Birch"}
    assert all(row["clustering_discovery_reporting_v1"]["prequential_status"]
               == "not_applicable_static_batch" for row in discovery)
    assert catalog["implementation_summary"][
        "clustering_discovery_reporting_variant_observations"] == 144
    ward = next(row for row in catalog["algorithms"] if row["algorithm_id"] == "CL-04")
    assert ward["adapter_status"] == "transductive_real_data_pilot_v1"
    assert ward["agglomerative_realdata_v1"]["variant_observation_count"] == 36
    assert ward["agglomerative_realdata_v1"]["prequential_status"] == "not_applicable_static_batch"
    assert catalog["implementation_summary"]["agglomerative_realdata_variant_observations"] == 36
    normal_anomaly = [row for row in catalog["algorithms"]
                      if "normal_only_anomaly_v2" in row]
    assert {row["algorithm"] for row in normal_anomaly} == {
        "IsolationForest", "LocalOutlierFactor novelty", "OneClassSVM", "EllipticEnvelope"}
    assert all(row["normal_only_anomaly_v2"]["normal_only_training"] for row in normal_anomaly)
    assert catalog["implementation_summary"]["normal_only_anomaly_variant_observations"] == 144
    assert catalog["implementation_summary"]["dbscan_real_data_variant_observations"] == 36
    assert catalog["implementation_summary"]["dbscan_real_data_v2_variant_observations"] == 36
    assert catalog["implementation_summary"]["planned_adapters"] == 42
    for row in catalog["algorithms"]:
        for variant in ("LM5", "LM10", "MOM5", "MOM10", "NAIVE"):
            assert row["variants"][variant]["class"] in builder.CLASSES


def test_pure_topology_algorithms_are_not_forced_into_moment_variants():
    catalog = json.loads((ROOT / "experiments/cross_domain_algorithm_catalog_v1.json").read_text())
    rows = {row["algorithm"]: row for row in catalog["algorithms"]}
    for method in ("Louvain", "Leiden"):
        assert rows[method]["variants"]["LM5"]["class"] == "not_applicable"
        assert rows[method]["variants"]["LM10"]["class"] == "not_applicable"
        assert rows[method]["variants"]["LM5"]["input_condition"] == "featureless graph"
