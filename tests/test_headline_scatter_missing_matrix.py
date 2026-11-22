import pandas as pd

from analysis.headline_scatter import pooled_cell_means


def test_a_model_without_an_intervention_matrix_does_not_stop_the_pooled_means(tmp_path, capsys):
    """gemma-3-270m has no v2 causal data: its intervention matrix is never written (cells are MISSING)."""
    for model in ("a", "b"):
        (tmp_path / f"summary_methods_{model}.csv").write_text("method_group\nm\n")
        pd.DataFrame({"m": [0.5, 0.7]}, index=["t1", "t2"]).to_csv(tmp_path / f"summary_matrix_detection_{model}.csv")
    pd.DataFrame({"m": [0.2, 0.4]}, index=["t1", "t2"]).to_csv(tmp_path / "summary_matrix_intervention_a.csv")
    out = pooled_cell_means([("a", tmp_path / "summary_methods_a.csv"), ("b", tmp_path / "summary_methods_b.csv")])
    row = out.set_index("method_group").loc["m"]
    assert row["n_detection_cells"] == 4 and row["n_intervention_cells"] == 2
    assert abs(row["intervention_score"] - 0.3) < 1e-9
    assert "no intervention matrix for b" in capsys.readouterr().out
