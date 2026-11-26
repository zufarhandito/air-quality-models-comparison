"""Publication-grade figure generators mirroring Chauhan et al. (2026)."""

from cist_gnn.visualization.plots import (
    CHAUHAN_2026_BENCHMARK,
    generate_all_figures,
    plot_feature_importance,
    plot_prediction_vs_actual,
    plot_station_graph,
    plot_training_convergence,
)

__all__ = [
    "CHAUHAN_2026_BENCHMARK",
    "generate_all_figures",
    "plot_feature_importance",
    "plot_prediction_vs_actual",
    "plot_station_graph",
    "plot_training_convergence",
]
