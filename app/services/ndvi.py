import rasterio
import os
import matplotlib.pyplot as plt
import numpy as np

def calculate_ndvi(red_path, nir_path, output_dir="../outputs"):
    os.makedirs(output_dir, exist_ok=True)

    if not os.path.exists(red_path) or not os.path.exists(nir_path):
        raise FileNotFoundError("Red or NIR band file does not exist.")

    with rasterio.open(red_path) as red_src:
        red = red_src.read(1)
        red_crs = red_src.crs
        red_res = red_src.res


    with rasterio.open(nir_path) as nir_src:
        nir=nir_src.read(1)
        nir_crs = nir_src.crs
        nir_res = nir_src.res


    if red.shape != nir.shape:
        raise ValueError("Red and NIR bands must have the same dimensions.")

    if red_crs != nir_crs:
        print("NDVI cannot be calculated: Red and NIR bands have different CRS.")

    if red_res != nir_res:
        print("NDVI cannot be calculated: Red and NIR bands must have the same resolution.")


    red = red.astype("float32")
    nir = nir.astype("float32")

    denominator = nir + red
    ndvi = np.divide(
        nir - red,
        denominator,
        out=np.full_like(nir, np.nan, dtype="float32"),
        where=denominator != 0
    )

    with rasterio.open(red_path) as src:
        profile = src.profile

    profile.update(
        dtype="float32",
        count=1,
        nodata=np.nan
    )

    with rasterio.open(os.path.join(output_dir, "ndvi.tif"), "w", **profile) as dst:
        dst.write(ndvi, 1)

    plt.figure()
    plt.imshow(ndvi, cmap="RdYlGn", vmin=-1, vmax=1)
    plt.colorbar(label="NDVI")
    plt.title("NDVI Map")

    vegetated_pixels = ndvi >= 0.1

    low_vegetation = (ndvi >= 0.1) & (ndvi < 0.3)
    moderate_vegetation = (ndvi >= 0.3) & (ndvi < 0.5)
    high_vegetation = ndvi >= 0.5

    valid_pixels = np.isfinite(ndvi)

    vegetated_percentage = np.mean(vegetated_pixels[valid_pixels]) * 100

    low_percentage = np.mean(low_vegetation[valid_pixels]) * 100
    moderate_percentage = np.mean(moderate_vegetation[valid_pixels]) * 100
    high_percentage = np.mean(high_vegetation[valid_pixels]) * 100

    vegetation_ndvi = ndvi[vegetated_pixels]
    if vegetation_ndvi.size == 0:
        average_vegetation_ndvi = None
        vegetation_condition = "No vegetation detected"
    else:
        average_vegetation_ndvi = np.nanmean(vegetation_ndvi)

        if average_vegetation_ndvi < 0.5:
            vegetation_condition = "Moderate"
        else:
            vegetation_condition = "High"

    average_ndvi = np.nanmean(ndvi) if np.any(valid_pixels) else None
    result = {
        "ndvi_available": True,
        "average_ndvi": (
            float(average_ndvi)
            if average_ndvi is not None
            else None
        ),
        "minimum_ndvi": float(np.nanmin(ndvi)),
        "maximum_ndvi": float(np.nanmax(ndvi)),
        "vegetated_percentage": float(vegetated_percentage),
        "low_vegetation_percentage": float(low_percentage),
        "moderate_vegetation_percentage": float(moderate_percentage),
        "high_vegetation_percentage": float(high_percentage),
        "average_vegetation_ndvi":(
            float(average_vegetation_ndvi)
            if average_vegetation_ndvi is not None
            else None
        ),
        "vegetation_condition": vegetation_condition
    }
    
    plt.savefig(
        os.path.join(output_dir, "ndvi_map.png"),
        dpi=300,
        bbox_inches="tight")

    result["ndvi_file"] = os.path.join(output_dir, "ndvi.tif")
    result["ndvi_map"] = os.path.join(output_dir, "ndvi_map.png")
    return result
