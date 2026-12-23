import pytest

from imagetrace.exact_search import exact_search


def feature(image_id, position, split="reference"):
    embedding = [0.0] * 512
    embedding[position] = 1.0
    return {"image_id": image_id, "embedding": embedding, "split": split}


def test_exact_known_nearest_neighbor_and_ties():
    refs = [feature("R003", 1), feature("R002", 0), feature("R001", 0)]
    queries = [feature("Q001", 0, "test")]
    ranked, statuses = exact_search(queries, refs, 3)
    assert [row["reference_id"] for row in ranked] == ["R001", "R002", "R003"]
    assert ranked[0]["score"] == 1 and ranked[0]["distance"] == 0
    assert statuses[0]["candidate_count"] == 3
    ranked, statuses = exact_search(queries, [])
    assert ranked == [] and statuses[0]["status"] == "no_candidates"


def test_spark_lsh_retrieves_known_neighbor():
    pytest.importorskip("pyspark")
    from imagetrace.lsh_search import build_lsh_index, close_lsh_index, lsh_search
    from imagetrace.preprocessing import create_spark_session

    config = {"spark": {"master": "local[2]", "shuffle_partitions": 2},
              "search": {"lsh_seed": 42, "lsh_num_hash_tables": 4, "lsh_bucket_length": 0.005}}
    spark = create_spark_session(config)
    try:
        refs = [feature("R001", 0)]
        opposite = feature("Q002", 0, "test")
        opposite["embedding"][0] = -1.0
        queries = [feature("Q001", 0, "test"), opposite]
        index = build_lsh_index(spark, refs, config)
        try:
            ranked, statuses = lsh_search(index, queries, refs)
            assert ranked[0]["reference_id"] == "R001"
            assert ranked[0]["distance"] == 0
            assert len({row["reference_id"] for row in ranked}) == len(ranked)
            assert statuses[0]["candidate_count"] == 1
            assert statuses[1]["candidate_count"] == 0
            assert statuses[1]["status"] == "no_candidates"
        finally:
            close_lsh_index(index)
    finally:
        spark.stop()
