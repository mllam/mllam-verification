"""Unit tests for the statistics module."""

import numpy as np
import xarray as xr

from mllam_verification.operations.statistics import (
    bias,
    compute_pipeline_statistic,
    rmse,
)


class TestComputePipelineStatistic:
    """Unit tests for the compute_pipeline_statistic function."""

    def test_compute_pipeline_statistic(self, da_prediction_2d_utc: xr.DataArray):
        """Test computing a pipeline statistic."""
        da_stat = compute_pipeline_statistic(
            [da_prediction_2d_utc],
            stats_op="mean",
            stats_op_kwargs={"dim": ["x", "y"]},
        )
        assert isinstance(da_stat, xr.DataArray)


class TestRmse:
    """Unit tests for the rmse function."""

    def test_rmse(
        self, da_prediction_2d_utc: xr.DataArray, da_reference_2d_utc: xr.DataArray
    ):
        """Test computing the root mean squared error."""
        da_rmse = rmse(da_prediction_2d_utc, da_reference_2d_utc, reduce_dims=["x", "y"])
        assert isinstance(da_rmse, xr.DataArray)
        assert "cell_methods" in da_rmse.attrs

    def test_rmse_dataset(
        self, da_prediction_2d_utc: xr.DataArray, da_reference_2d_utc: xr.DataArray
    ):
        """Test computing the root mean squared error for datasets."""
        ds_rmse = rmse(
            da_prediction_2d_utc.to_dataset(name="t2m"),
            da_reference_2d_utc.to_dataset(name="t2m"),
            reduce_dims=["x", "y"],
        )
        assert isinstance(ds_rmse, xr.Dataset)
        assert "cell_methods" in ds_rmse["t2m"].attrs


class TestBias:
    """Unit tests for the bias function."""

    def test_bias(self, da_reference_2d_utc: xr.DataArray):
        """Test computing the mean error for a prediction with a known bias."""
        known_bias = 2.0
        da_prediction = da_reference_2d_utc + known_bias
        da_bias = bias(da_prediction, da_reference_2d_utc, reduce_dims=["x", "y"])
        assert isinstance(da_bias, xr.DataArray)
        assert "mean_error" in da_bias.attrs["cell_methods"]
        np.testing.assert_allclose(da_bias.values, known_bias)

    def test_bias_dataset(self, da_reference_2d_utc: xr.DataArray):
        """Test computing the mean error for datasets."""
        known_bias = -1.5
        ds_prediction = (da_reference_2d_utc + known_bias).to_dataset(name="t2m")
        ds_bias = bias(
            ds_prediction,
            da_reference_2d_utc.to_dataset(name="t2m"),
            reduce_dims=["x", "y"],
        )
        assert isinstance(ds_bias, xr.Dataset)
        np.testing.assert_allclose(ds_bias["t2m"].values, known_bias)
