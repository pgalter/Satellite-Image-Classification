#paula, to download data needed for the extention
# paula create environment and add imports necessary for ...


"""
Downloads:
- Sentinel-2 summer 2018 RGB imagery
- Sentinel-2 summer 2025 RGB imagery
- Landsat 8 summer 2018 surface temperature
- Landsat 8 summer 2025 surface temperature
- Surface temperature difference map
- 64x64 RGB PNG patches for the existing EuroSAT CNN

to run:
    python scripts/04_download_small_area.py
"""

from pathlib import Path

import ee
import geemap
import numpy as np
import rasterio
from PIL import Image


"""
varaibles / parameters
"""
REFLECTANCE_MAX = 0.275   #  RGB stretch: 2750 / 10000 maps to full white

EE_PROJECT_ID = "climate-barcelona"

# compare the same summer period in both years
YEARS = [2018, 2025]
#summer period
START_MONTH_DAY = "06-01"
END_MONTH_DAY = "09-01"

# each cnn image will contain 64 x 64 pixels
PATCH_SIZE = 64

# reject patches with more than 2% invalid or cloudy pixels
MIN_VALID_FRACTION = 0.98

# length of one side of each square in metres
SIDE_KM = 10
HALF_SIDE_M = SIDE_KM * 500 # 10x500=5km from the city center outwards


# create the output folders inside the project folders to add the data to our local repo
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # the eurosat folder
OUTPUT_DIR = PROJECT_ROOT / "data" / f"climate_extension_{SIDE_KM}km"
PATCH_DIR = OUTPUT_DIR / "cnn_patches"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PATCH_DIR.mkdir(parents=True, exist_ok=True)

NODATA = -9999

# with SIDE_KM = 10, each study area is ~1000 x 1000 px at 10 m (~16 MB),
# which already fits under the 48 MB download limit, so no splitting is needed
TILES_PER_SIDE = 1
EARLY_YEAR, LATE_YEAR = YEARS


"""
Connecting to google earth engine
"""

# try to use existing climate-barcelona as the name, ee stands for earth engine
try:
    ee.Initialize(project=EE_PROJECT_ID)


# authenticate if this computer has not been connected before
except Exception:
    ee.Authenticate()
    ee.Initialize(project=EE_PROJECT_ID)

print("google earth API connected successfully")



"""
land boundaries of Spain and France.
we exclude the sea while allowing our study areas to pass across the French border.
"""

# Load level0 contains national boundaries to later load the map of only spain and france
countries = ee.FeatureCollection("FAO/GAUL/2015/level0")

# only Spain and France
spain_france = countries.filter(ee.Filter.inList(
    "ADM0_NAME",
    ["Spain", "France"])
)

land_geometry = spain_france.geometry()

# to make coordinates in metres
utm = ee.Projection("EPSG:25831")

# combine the land boundary 
land_geometry = land_geometry.transform(utm, 1)

print("Spain and France land boundaries combined successfully")



"""create two 10 km by 10 km study areas
i.e. have a 10km x10km square around barceona, puigcerdà (5km in each direction from the city center)
including france and excluding the sea

"""




def create_study_area(lon: float, lat: float):
    """
    Creates a 10 km x 10 km square around a city.
    Includes land in Spain and France, but excludes the sea.
    """

    # Converts the city centre from longitude/latitude to metres
    point = ee.Geometry.Point([lon, lat]).transform(utm, 1)

    # projected x and y coordinates
    coords = ee.List(point.coordinates())
    x = ee.Number(coords.get(0))
    y = ee.Number(coords.get(1))

    # 10 km x10 km square around the city
    square = ee.Geometry.Rectangle(
        [x.subtract(HALF_SIDE_M), y.subtract(HALF_SIDE_M),
            x.add(HALF_SIDE_M),
            y.add(HALF_SIDE_M)],
        proj=utm,
        geodesic=False,)

    # we keep france since puigcerdà is in the border between france and spain
    study_area = square.intersection(
        land_geometry,
        ee.ErrorMargin(1)
    )

    return study_area



# approximate city centre coordinates, in longitude, latitude
CITY_COORDINATES = {
    "barcelona": (2.1734, 41.3851),
    "puigcerda": (1.9275, 42.4316),
}

# geometry for each of the two study areas with france included
STUDY_AREAS = {
    name: create_study_area(lon, lat)
    for name, (lon, lat) in CITY_COORDINATES.items() }

# print the actual land area after clipping
for name, region in STUDY_AREAS.items():
    area = region.area().divide(1e6).getInfo()
    print(f"[study area] {name}: {area:.1f} km²")


print("two catalonia study areas created")



"""
sentinel-2 imagery downloading
"""

# function inspired from ee webstite: preprocessing data to mask clouds
def mask_sentinel2(image: ee.Image):
    """Mask clouds, cloud shadows, cirrus, snow and invalid Sentinel-2 pixels."""

    # read the scene classification layer, which labels different surface conditions
    scl = image.select("SCL")

    # identify pixels that should be excluded from the composite (taken from google earth)
    bad = (
        scl.eq(0)   # no data
        .Or(scl.eq(1))   # saturated or defective pixels
        .Or(scl.eq(3))   # cloud shadows
        .Or(scl.eq(7))   # low-probability cloud or unclassified pixels
        .Or(scl.eq(8))   # medium-probability clouds
        .Or(scl.eq(9))   # high-probability clouds
        .Or(scl.eq(10))  # cirrus
        .Or(scl.eq(11))  # snow and ice
    )

    # keep only pixels that are not marked as unsuitable
    return image.updateMask(bad.Not())


#take the clouds out
def get_sentinel_composite(year: int, region: ee.Geometry):
    """to make a cloud masked Sentinel-2 RGB composite for one region and year."""

    # start and end dates for the selected summer period
    start_date = f"{year}-{START_MONTH_DAY}"
    end_date = f"{year}-{END_MONTH_DAY}"

    # access harmonised Sentinel-2 surface-reflectance observations over this region
    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 60))
        .map(mask_sentinel2)
    )

    # count the available scenes before creating the composite
    image_count = collection.size().getInfo()
    print(f"[sentinel-2] {year}: {image_count} scenes found")

    # stop if no satellite observations are available for this region and period
    if image_count == 0:
        raise RuntimeError(
            f"No Sentinel-2 images found for {year}. "
        )

    # preserve the 10 m projection of the red band
    first_image = ee.Image(collection.first())
    projection = first_image.select("B4").projection()

    # combine the available observations using the median value at each pixel
    composite = collection.median().setDefaultProjection(projection).clip(region)

    # select red, green and blue bands in the same order used by EuroSAT RGB
    # multiply by the scale factor to convert stored values to reflectance
    rgb = (
        composite.select(["B4", "B3", "B2"])
        .multiply(0.0001)
        .rename(["red", "green", "blue"])
    )

    # mark pixels as valid only when all two rgb bands contain data
    valid = (
        rgb.mask()
        .reduce(ee.Reducer.min())
        .rename("valid")
        .unmask(0)
    )

    # fill masked rgb pixels with a nodata value and keep the validity band
    export_image = (
        rgb.unmask(-9999)
        .addBands(valid.toFloat())
        .toFloat()
        .clip(region)
    )

    return export_image


"""
prepare landsat 8 surface-temperature data"""


#function inspired by the given mask function from the database guide at ee
def prepare_landsat_temperature(image: ee.Image):
    """Mask poor quality Landsat observations and convert temperature to Celsius."""

    # read the pixel quality band
    qa = image.select("QA_PIXEL")

    # remove fill, dilated cloud, cirrus, cloud, cloud shadow and snow pixels
    clear = qa.bitwiseAnd(1 << 0).eq(0)
    for bit in [1, 2, 3, 4, 5]:
        clear = clear.And(qa.bitwiseAnd(1 << bit).eq(0))

    # select the Landsat surface-temperature band
    temperature = image.select("ST_B10")

    # apply the official scale factor and offset to convert stored values to Kelvin
    temperature = temperature.multiply(0.00341802).add(149.0)

    # convert Kelvin to Celsius and give the band a clear name
    temperature = temperature.subtract(273.15).rename("lst_c")

    # keep only temperature pixels passing the quality mask
    return temperature.updateMask(clear)


def get_landsat_composite(year: int, region: ee.Geometry):
    """Build a cloud masked Landsat 8 surface-temperature composite."""

    # define the same summer period used for Sentinel-2
    start_date = f"{year}-{START_MONTH_DAY}"
    end_date = f"{year}-{END_MONTH_DAY}"

    # access Landsat 8 Collection 2 Level-2 surface-temperature observations
    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(region)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("PROCESSING_LEVEL", "L2SP"))
        .filter(ee.Filter.lt("CLOUD_COVER", 70))
        .map(prepare_landsat_temperature)
    )

    # count available scenes before creating the composite
    image_count = collection.size().getInfo()
    print(f"[landsat] {year}: {image_count} scenes found")

    # stop if no surface-temperature observations 
    if image_count == 0:
        raise RuntimeError(
            f"No Landsat surface-temperature scenes found for {year}. "
        )

    # keep the projection of the original thermal band
    first_image = ee.Image(collection.first())
    projection = first_image.select("lst_c").projection()

    #  median surface temperature at each pixel
    composite = collection.median().setDefaultProjection(projection).clip(region)

    return composite.select("lst_c")





"""create cnn image patches from a downloaded rgb image
"""

def create_cnn_patches(image_path: Path, year: int, region_name: str, tile_id: str):
    """Split one Sentinel-2 GeoTIFF into valid 64x64 RGB PNG patches."""

    # store each region and year in its own folder to prevent filename collisions
    year_folder = PATCH_DIR / region_name / str(year)
    year_folder.mkdir(parents=True, exist_ok=True)

    # open the downloaded geotiff
    with rasterio.open(image_path) as src:

        # check that the rgb bands and validity band are present
        if src.count < 4:
            raise RuntimeError(
                f"Expected four bands in {image_path}, found {src.count}"
            )

        # read the red, green and blue bands as reflectance values
        rgb = src.read([1, 2, 3]).astype(np.float32)

        # read the fourth band, where 1 means valid and 0 means invalid
        valid = src.read(4) > 0.5

        # rearrange the array from (bands, rows, columns) to (rows, columns, bands)
        rgb = np.moveaxis(rgb, 0, -1)

        # get the raster dimensions
        height, width, _ = rgb.shape
        number_created = 0

        # move down the image in 64pixel steps
        for row in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):

            # move across the image in non-overlapping 64pixel steps
            for col in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):

                # extract one rgb patch
                patch = rgb[row:row + PATCH_SIZE,
                    col:col + PATCH_SIZE,
                    :,].copy()

                # extract the matching validity mask
                patch_valid = valid[row:row + PATCH_SIZE,
                    col:col + PATCH_SIZE,
                ]

                # calculate the proportion of usable pixels in this patch
                valid_fraction = patch_valid.mean()
                

                # skip patches with too many cloudy or missing pixels
                if valid_fraction < MIN_VALID_FRACTION:
                    continue

                # fill any remaining invalid pixels with the median valid colour
                fill_values = np.median(patch[patch_valid], axis=0)
                patch[~patch_valid] = fill_values

                # keep reflectance values within the expected zero-to-one range
                patch = np.clip(patch / REFLECTANCE_MAX, 0.0, 1.0)

                # convert reflectance values to 8-bit rgb pixels
                patch = np.round(patch * 255).astype(np.uint8)

                # top-left corner of the patch in map coordinates (EPSG:25831, metres)
                x_min, y_max = src.transform * (col, row)

                filename = (f"{region_name}_{year}_{tile_id}_row{row:04d}_col{col:04d}"
                            f"_x{int(round(x_min))}_y{int(round(y_max))}.png")
                Image.fromarray(patch).save(year_folder / filename)   # mode="RGB" is deprecated, not needed

                number_created += 1

    # show how many valid patches were created for this region and year
    print(f"[patches] {region_name} {year}: "
        f"{number_created} valid 64x64 images created")

    return number_created



"""
helpers that avoid an error"""

def create_tiles(lon: float, lat: float, region: ee.Geometry):
    """Split a study area into square tiles small enough to download directly, we don't want to use directly the study area."""
    cx, cy = ee.Geometry.Point([lon, lat]).transform(utm, 1).coordinates().getInfo()

    tile_m = 2 * HALF_SIDE_M /TILES_PER_SIDE
    x0, y0 = cx - HALF_SIDE_M, cy - HALF_SIDE_M

    tiles = {}
    for i in range(TILES_PER_SIDE):
        for j in range(TILES_PER_SIDE):
            square = ee.Geometry.Rectangle(
                [x0 + i * tile_m, y0 + j * tile_m, x0 + (i + 1) * tile_m, y0 + (j + 1) * tile_m],
                proj=utm,
                geodesic=False,
            )
            tile = square.intersection(region, ee.ErrorMargin(1))

            # skip tiles that are in the sea if any
            if tile.area(1).getInfo() > 0:
                tiles[f"r{j}c{i}"] = tile
    return tiles


def export_if_missing(make_image, output_file: Path, scale: int, region: ee.Geometry):
    """Download only if the file isnt already on disk. Fail if the download fails."""
    if output_file.exists() and output_file.stat().st_size > 0:
        print(f"skip {output_file.name} already exists")
        return

    # make_image is a function so no Earth Engine work happens when the file is cached
    geemap.ee_export_image(
        make_image(),
        filename=str(output_file),
        scale=scale,
        crs="EPSG:25831",
        region=region,
        file_per_band=False,
    )

    if not (output_file.exists() and output_file.stat().st_size > 0):
        raise RuntimeError(f"Download failed for {output_file}")
    print(f"[saved] {output_file}")


def make_temperature_difference(file_2018: Path, file_2025: Path, out_file: Path):
    """2025 -2018 temperature, computed locally from the two downloaded rasters."""
    if out_file.exists():
        print(f"skip {out_file.name} already exists")
        return

    with rasterio.open(file_2018) as a, rasterio.open(file_2025) as b:
        t15 = a.read(1)
        t25 = b.read(1)
        profile = a.profile

    bad = (t15 == NODATA) | (t25 == NODATA)
    diff = np.where(bad, NODATA, t25 - t15).astype("float32")

    profile.update(count=1, dtype="float32", nodata=NODATA)
    with rasterio.open(out_file, "w", **profile) as dst:
        dst.write(diff, 1)
    print(f"saved {out_file}")





"""download and process all two study areas"""

for region_name, region in STUDY_AREAS.items():

    print("\n===================================")
    print(f"processing region: {region_name.upper()}")

    region_dir = OUTPUT_DIR / region_name
    region_dir.mkdir(parents=True, exist_ok=True)

    lon, lat = CITY_COORDINATES[region_name]
    tiles = create_tiles(lon, lat, region)
    print(f"[tiles] {region_name}: {list(tiles.keys())}")

    # a Sentinel-2, one file per tile per year
    for tile_id, tile in tiles.items():
        for year in YEARS:
            export_if_missing(
                lambda: get_sentinel_composite(year, tile),
                region_dir / f"sentinel2_{year}_{tile_id}.tif",
                scale=10,
                region=tile,
            )

    #b Landsat temperature 
    temperature_files = {}
    for year in YEARS:
        temperature_files[year] = region_dir/ f"temperature_{year}.tif"
        export_if_missing(
            lambda: get_landsat_composite(year, region).unmask(NODATA),
            temperature_files[year],
            scale=640,
            region=region,
        )

    # 8 temperature difference, computed locally
    make_temperature_difference(
        temperature_files[EARLY_YEAR],
        temperature_files[LATE_YEAR],
        region_dir / f"temperature_change_{LATE_YEAR}_minus_{EARLY_YEAR}.tif",
    )

    # CNN patches
    for tile_id in tiles:
        for year in YEARS:
            create_cnn_patches(
                region_dir / f"sentinel2_{year}_{tile_id}.tif",
                year, region_name, tile_id,
            )






print("\n===================================")
print("all two study areas are done")

# print the selected regions and years
print("regions processed:", list(STUDY_AREAS.keys()))
print("years processed:", YEARS)

# print the main output locations
print("output directory:", OUTPUT_DIR.resolve())
print("cnn patch directory:", PATCH_DIR.resolve())
