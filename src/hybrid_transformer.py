import numpy as np

from sklearn.base import (
    BaseEstimator,
    TransformerMixin,
    clone
)

from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted


class KMeansFeatureTransformer(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        clustering_pipeline,
        mode="combined"
    ):

        self.clustering_pipeline = clustering_pipeline
        self.mode = mode

    def fit(self, X, y=None):

        if self.mode not in [
            "membership",
            "distance",
            "combined"
        ]:

            raise ValueError(
                "Invalid hybrid feature mode"
            )

        self.pipeline_ = clone(
            self.clustering_pipeline
        )

        # The target is deliberately not passed.
        self.pipeline_.fit(X)

        labels = self.pipeline_.predict(X)

        self.n_clusters_ = (
            self.pipeline_
            .named_steps["kmeans"]
            .n_clusters
        )

        self.encoder_ = OneHotEncoder(
            categories=[
                np.arange(self.n_clusters_)
            ],
            handle_unknown="ignore",
            sparse_output=False
        )

        self.encoder_.fit(
            labels.reshape(-1, 1)
        )

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            ["pipeline_", "encoder_"]
        )

        labels = self.pipeline_.predict(X)

        membership = self.encoder_.transform(
            labels.reshape(-1, 1)
        )

        distances = self.pipeline_.transform(X)

        if self.mode == "membership":

            return membership

        if self.mode == "distance":

            return distances

        return np.hstack([
            membership,
            distances
        ])

    def get_feature_names_out(
        self,
        input_features=None
    ):

        check_is_fitted(self, "pipeline_")

        membership_names = [
            f"cluster_membership_{k}"
            for k in range(self.n_clusters_)
        ]

        distance_names = [
            f"cluster_distance_{k}"
            for k in range(self.n_clusters_)
        ]

        if self.mode == "membership":
            names = membership_names

        elif self.mode == "distance":
            names = distance_names

        else:
            names = (
                membership_names +
                distance_names
            )

        return np.asarray(
            names,
            dtype=object
        )