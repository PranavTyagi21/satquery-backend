import os

import matplotlib.pyplot as plt
import numpy as np
import rasterio


def calculate_ndvi(
    red_path,
    nir_path,
    output_dir="../outputs",
    red_band=1,
    nir_band=1,
):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(red_path):
        raise FileNotFoundError("Red band file does not exist.")

    if not os.path.exists(nir_path):
        raise FileNotFoundError("NIR band file does not exist.")

    with rasterio.open(red_path) as red_src:
        if red_band < 1 or red_band > red_src.count:
            raise ValueError("Invalid Red band number.")

        red = red_src.read(red_band)
        red_crs = red_src.crs
        red_res = red_src.res

    with rasterio.open(nir_path) as nir_src:
        if nir_band < 1 or nir_band > nir_src.count:
            raise ValueError("Invalid NIR band number.")

        nir = nir_src.read(nir_band)
        nir_crs = nir_src.crs
        nir_res = nir_src.res

    if red.shape != nir.shape:
        raise ValueError(
            "Red and NIR bands must have the same dimensions."
        )

    if red_crs != nir_crs:
        raise ValueError(
            "Red and NIR bands must have the same CRS."
        )

    if red_res != nir_res:
        raise ValueError(
            "Red and NIR bands must have the same resolution."
        )

    red = red.astype("float32")
    nir = nir.astype("float32")

    denominator = nir + red

    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.full_like(
            nir,
            np.nan,
            dtype="float32",
        ),
        where=denominator != 0,
    )

    with rasterio.open(red_path) as src:
        profile = src.profile

    profile.update(
        dtype="float32",
        count=1,
        nodata=np.nan,
    )

    with rasterio.open(
        os.path.join(output_dir, "ndvi.tif"),
        "w",
        **profile,
    ) as dst:
        dst.write(ndvi, 1)

    valid_pixels = np.isfinite(ndvi)

    if not np.any(valid_pixels):
        raise ValueError("NDVI contains no valid pixels.")

    average_ndvi = np.nanmean(ndvi)
    minimum_ndvi = np.nanmin(ndvi)
    maximum_ndvi = np.nanmax(ndvi)

    vegetated_pixels = (
        (ndvi >= 0.1) & valid_pixels
    )

    low_vegetation = (
        (ndvi >= 0.1)
        & (ndvi < 0.3)
        & valid_pixels
    )

    moderate_vegetation = (
        (ndvi >= 0.3)
        & (ndvi < 0.5)
        & valid_pixels
    )

    high_vegetation = (
        (ndvi >= 0.5)
        & valid_pixels
    )

    total_valid_pixels = np.sum(valid_pixels)

    vegetated_percentage = (
        np.sum(vegetated_pixels)
        / total_valid_pixels
        * 100
    )

    low_percentage = (
        np.sum(low_vegetation)
        / total_valid_pixels
        * 100
    )

    moderate_percentage = (
        np.sum(moderate_vegetation)
        / total_valid_pixels
        * 100
    )

    high_percentage = (
        np.sum(high_vegetation)
        / total_valid_pixels
        * 100
    )

    vegetation_ndvi = ndvi[vegetated_pixels]

    if vegetation_ndvi.size == 0:
        average_vegetation_ndvi = None
        vegetation_condition = "No vegetation detected"
    else:
        average_vegetation_ndvi = np.nanmean(
            vegetation_ndvi
        )

        if average_vegetation_ndvi < 0.5:
            vegetation_condition = "Moderate"
        else:
            vegetation_condition = "High"

    result = {
        "ndvi_available": True,
        "average_ndvi": float(average_ndvi),
        "minimum_ndvi": float(minimum_ndvi),
        "maximum_ndvi": float(maximum_ndvi),
        "vegetated_percentage": float(
            vegetated_percentage
        ),
        "low_vegetation_percentage": float(
            low_percentage
        ),
        "moderate_vegetation_percentage": float(
            moderate_percentage
        ),
        "high_vegetation_percentage": float(
            high_percentage
        ),
        "average_vegetation_ndvi": (
            float(average_vegetation_ndvi)
            if average_vegetation_ndvi is not None
            else None
        ),
        "vegetation_condition": vegetation_condition,
    }

    plt.figure()
    plt.imshow(
        ndvi,
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
    )
    plt.colorbar(label="NDVI")
    plt.title("NDVI Map")

    plt.savefig(
        os.path.join(output_dir, "ndvi_map.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()

    result["ndvi_file"] = os.path.join(
        output_dir,
        "ndvi.tif",
    )
    result["ndvi_map"] = os.path.join(
        output_dir,
        "ndvi_map.png",
    )

    return result