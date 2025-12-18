import re
import os
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image, ImageStat
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(os.getcwd())
CSV_PATH = BASE_DIR / "properties.csv"
DESC_DIR = BASE_DIR / "descriptions"
IMG_DIR = BASE_DIR / "images"
FIGURES_DIR = BASE_DIR / "grafai"
RANDOM_STATE = 42
COLUMN_NAMES = [
    "reference",
    "location",
    "price_raw",
    "title",
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
    "outdoor_surface_sqm",
    "feature_list",
]

DROP_COLUMNS = ["reference", "plot_area_sqm", "number_of_images"]


def drop_unneeded_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=DROP_COLUMNS, errors="ignore")


TEXT_KEYWORDS = {
    "has_pool": ["pool", "piscina"],
    "has_sea_view": ["sea view", "seaview", "mar sea", "ocean view"],
    "has_garage": ["garage", "garaje", "parking"],
    "has_close_to_town": ["close to town", "near town", "walking distance to town"],
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CONTINUOUS_FEATURES = [
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
    "outdoor_surface_sqm",
    "plot_area_sqm",
    "total_surface",
    "feature_count",
    "description_length",
    "number_of_images",
    "average_brightness",
    "average_contrast",
    "avg_red",
    "avg_green",
    "avg_blue",
]


MIN_TAG_FREQUENCY = 50

REQUIRED_UI_COLUMNS = [
    "location",
    "property_type",
    "bedrooms",
    "bathrooms",
    "indoor_surface_sqm",
]

RESIDENTIAL_PROPERTY = {"Villa", "House", "Townhouse", "Apartment"}

PROPERTY_TYPE_CLASSIFICATION = {
    "detached villa": "Villa",
    "villa": "Villa",
    "detached": "House",
    "semi-detached": "House",
    "house": "House",
    "town house": "Townhouse",
    "townhouse": "Townhouse",
    "apartment": "Apartment",
    "ground flat": "Apartment",
    "plot": "Plot",
    "land": "Plot",
    "cafe": "Commercial",
    "restaurant": "Commercial",
    "bar / nightclub": "Commercial",
    "bar": "Commercial",
    "shop": "Commercial",
    "warehouse": "Commercial",
    "storage": "Commercial",
    "office": "Office",
    "garage": "Parking",
    "parking": "Parking",
}

PROPERTY_TYPE_BEDROOM_PATTERN = re.compile(r"^\s*\d+\s+bedroom(?:s)?\s*", re.IGNORECASE)


def extractPropertyTypeRaw(title: str) -> str:
#property type bet jeigu bedroom su regex praclearina
    if not isinstance(title, str) or not title.strip():
        return "Other"
    cleaned = PROPERTY_TYPE_BEDROOM_PATTERN.sub("", title).strip()
    if not cleaned:
        cleaned = title.strip()
    return cleaned.title()

#:#
def mapToCanonicalPropertyType(rawType: str) -> str:
    normalized = str(rawType).strip().lower()
    if not normalized:
        return "Other"
    return PROPERTY_TYPE_CLASSIFICATION.get(normalized, "Other")


def ensureFiguresDir() -> None:
    FIGURES_DIR.mkdir(exist_ok=True)


def plotHistogramsBeforeAfter(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        dataBefore = beforeDf[col].dropna()
        dataAfter = afterDf[col].dropna()
        if dataBefore.empty or dataAfter.empty:
            plt.close(fig)
            continue
        bins = 30
        axes[0].hist(dataBefore, bins=bins, color="skyblue", edgecolor="black")
        axes[0].set_title("Pries valyma")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Count")

        axes[1].hist(dataAfter, bins=bins, color="lightgreen", edgecolor="black")
        axes[1].set_title("Po Valymo")
        axes[1].set_xlabel(col)
        axes[1].set_ylabel("Count")
        fig.suptitle(f"{col} histograma pries ir po valymo")
        fig.tight_layout()
        safeCol = col.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"{safeCol.lower()}HistogramaPiresPo.png")
        plt.close(fig)


def plotBoxplotsBeforeAfter(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    for col in columns:
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))
        dataBefore = beforeDf[col].dropna()
        dataAfter = afterDf[col].dropna()
        if dataBefore.empty or dataAfter.empty:
            plt.close(fig)
            continue
        axes[0].boxplot(dataBefore, vert=True)
        axes[0].set_title("Pries valyma")
        axes[0].set_ylabel(col)
        axes[1].boxplot(dataAfter, vert=True)
        axes[1].set_title("Po Valymo")
        axes[1].set_ylabel(col)

        fig.suptitle(f"{col} boxplot pries ir po IQR")
        fig.tight_layout()
        safeCol = col.replace(" ", "_")
        fig.savefig(FIGURES_DIR / f"{safeCol.lower()}BoxPlotPriesPo.png")
        plt.close(fig)


def plotCorrelationHeatmaps(beforeDf: pd.DataFrame, afterDf: pd.DataFrame, columns: list[str]) -> None:
    ensureFiguresDir()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    beforeCorr = beforeDf[columns].corr()
    afterCorr = afterDf[columns].corr()
    sns.heatmap(
        beforeCorr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[0],
    )
    axes[0].set_title("Koreliacija pries valyma")
    sns.heatmap(
        afterCorr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        ax=axes[1],
    )
    axes[1].set_title("Koreliacija po valymo")

    fig.suptitle("Koreliacijos palyginimas pries ir po valymo")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "CorrelationHeatMapBeforeAfter.png")
    plt.close(fig)


def normalizeFeatureTag(rawTag: str) -> str:
    cleaned = rawTag.strip().lower()
    if not cleaned:
        return ""
    return cleaned.replace(" ", "_")

#jei mazai tokiu tag dataset paskirstom i has_other_feature
def extractFeatureTags(dataFrame: pd.DataFrame, minFrequency: int = MIN_TAG_FREQUENCY) -> tuple[pd.DataFrame, list[str]]:
    tagCounter: Counter[str] = Counter()
    tagMap: dict[int, set[str]] = {}
    for idx, rawFeatures in zip(dataFrame.index, dataFrame["feature_list"].fillna("")):
        normalizedTags: set[str] = set()
        for rawTag in rawFeatures.split("|"):
            normalized = normalizeFeatureTag(rawTag)
            if normalized:
                normalizedTags.add(normalized)
        tagMap[idx] = normalizedTags
        tagCounter.update(normalizedTags)

    #Freq filtravikas palieka populiarius tags
    selectedTags = sorted([tag for tag, count in tagCounter.items() if count >= minFrequency])
    selectedSet = set(selectedTags)
    tagColumns = [f"has_{tag}" for tag in selectedTags]
    allColumns = tagColumns + ["has_other_feature"]
    tagMatrix = pd.DataFrame(0, index=dataFrame.index, columns=allColumns, dtype=int)

    for idx, tags in tagMap.items():
        for tag in tags:
            if tag in selectedSet:
                tagMatrix.at[idx, f"has_{tag}"] = 1
        if any(tag not in selectedSet for tag in tags):
            tagMatrix.at[idx, "has_other_feature"] = 1

    return tagMatrix, allColumns


def loadProperties(csvPath: Path) -> pd.DataFrame:
    dataFrame = pd.read_csv(csvPath, header=None, names=COLUMN_NAMES)
    #€1,250,000 i 1250000
    dataFrame["price_eur"] = (
        dataFrame["price_raw"]
        .astype(str)
        .str.replace("€", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    dataFrame["price_eur"] = pd.to_numeric(dataFrame["price_eur"], errors="coerce")
    numericCols = ["bedrooms", "bathrooms", "indoor_surface_sqm", "outdoor_surface_sqm"]
    #numeric
    for col in numericCols:
        dataFrame[col] = pd.to_numeric(dataFrame[col], errors="coerce")
    #lovos tulikai daugiau uz 20
    # dataFrame.loc[dataFrame["bedrooms"] > 20, "bedrooms"] = np.nan
    # dataFrame.loc[dataFrame["bathrooms"] > 20, "bathrooms"] = np.nan
    
    #Raw type ir apkarpyta type
    dataFrame["property_type_raw"] = dataFrame["title"].apply(extractPropertyTypeRaw)
    dataFrame["property_type"] = dataFrame["property_type_raw"].apply(mapToCanonicalPropertyType)

    #Plots neturi bedroom/bathroom 
    dataFrame["plot_area_sqm"] = np.nan
    plotMask = dataFrame["property_type"] == "Plot"
    dataFrame.loc[plotMask, "plot_area_sqm"] = pd.to_numeric(dataFrame.loc[plotMask, "bedrooms"], errors="coerce")
    dataFrame.loc[plotMask, ["bedrooms", "bathrooms", "indoor_surface_sqm"]] = np.nan

    #isskiriam commericail,office,parking
    nonResidentialMask = dataFrame["property_type"].isin(["Commercial", "Office", "Parking"])
    dataFrame.loc[nonResidentialMask, ["bedrooms", "bathrooms"]] = np.nan
    dataFrame["feature_list"] = dataFrame["feature_list"].fillna("")
    dataFrame["feature_count"] = [0 if x == "" else len(x.split("|")) for x in dataFrame["feature_list"]]
    # print(dataFrame.to_string())
    return dataFrame


def describeDataset(dataFrame: pd.DataFrame, numericCols: list[str], categoricalCols: list[str]) -> None:
    dataFrame.sort_index()
    print("Dataset dydis:", dataFrame.shape)
    # print()
    # print("Stulpeliu tipai:")
    # print(dataFrame.dtypes)
    print()
    print("Skaitiniai apibudinti:")
    print(dataFrame[numericCols].describe().transpose())
    print()
    print("Top kategoriniai dydziai:")
    for col in categoricalCols:
        print()
        print(f"{col} Value dydis top(5):")
        print(dataFrame[col].value_counts().head())


def extractTextFeatures(dataFrame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for ref in dataFrame["reference"]:
        descPath = DESC_DIR / f"{ref}.txt"
        textLower = ""
        if descPath.exists():
            try:
                rawText = descPath.read_text(encoding="utf-8", errors="ignore")
                textLower = rawText.lower()
            except Exception:
                textLower = ""
        words = textLower.split()
        feature = {
            "reference": ref,
            "description_length": float(len(words)) if textLower else np.nan,
        }
        for featureName, keywords in TEXT_KEYWORDS.items():
            feature[featureName] = int(any(keyword in textLower for keyword in keywords)) if textLower else 0
        records.append(feature)
    return pd.DataFrame(records)


def compute_image_features_from_sources(folder_path: Path | None = None, explicit_paths: list[Path] | None = None) -> dict[str, float | int]:
    candidate_files: list[Path] = []

    if folder_path is not None:
        try:
            folder = Path(folder_path)
            if folder.exists() and folder.is_dir():
                for image_path in folder.iterdir():
                    if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                        candidate_files.append(image_path)
        except Exception:
            pass

    if explicit_paths:
        for path in explicit_paths:
            try:
                candidate = Path(path)
            except Exception:
                continue
            if candidate.exists() and candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                candidate_files.append(candidate)

    unique_files: list[Path] = []
    seen: set[Path] = set()
    for file_path in candidate_files:
        try:
            resolved = file_path.resolve()
        except Exception:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        unique_files.append(file_path)

    brightnessValues: list[float] = []
    contrastValues: list[float] = []
    redValues: list[float] = []
    greenValues: list[float] = []
    blueValues: list[float] = []
    processed_images = 0

    for image_path in unique_files:
        try:
            with Image.open(image_path) as img:
                rgbImg = img.convert("RGB")
                rgbStats = ImageStat.Stat(rgbImg)
                meanR, meanG, meanB = rgbStats.mean
                redValues.append(meanR)
                greenValues.append(meanG)
                blueValues.append(meanB)

                grayImg = rgbImg.convert("L")
                grayStats = ImageStat.Stat(grayImg)
                brightness = float(grayStats.mean[0])
                contrast = float(grayStats.stddev[0])
                brightnessValues.append(brightness)
                contrastValues.append(contrast)
            processed_images += 1
        except Exception:
            continue

    return {
        "number_of_images": processed_images,
        "average_brightness": float(np.mean(brightnessValues)) if brightnessValues else np.nan,
        "average_contrast": float(np.mean(contrastValues)) if contrastValues else np.nan,
        "avg_red": float(np.mean(redValues)) if redValues else np.nan,
        "avg_green": float(np.mean(greenValues)) if greenValues else np.nan,
        "avg_blue": float(np.mean(blueValues)) if blueValues else np.nan,
    }


def extractImageFeatures(dataFrame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for ref in dataFrame["reference"]:
        folder = IMG_DIR / ref
        feature_dict = compute_image_features_from_sources(folder_path=folder)
        record = {"reference": ref}
        record.update(feature_dict)
        records.append(record)
    return pd.DataFrame(records)


def logDataQuality(dataFrame: pd.DataFrame, numericCols: list[str]) -> None:
    print()
    print("Trukstamos reiskmes pagal stulpeli:")
    print(dataFrame.isnull().sum())
    print()
    print("Outlier kiekis naudojant IQR:")
    for col in numericCols:
        seriesData = dataFrame[col].dropna()
        if seriesData.empty:
            continue
        q1 = seriesData.quantile(0.25)
        q3 = seriesData.quantile(0.75)
        iqr_value = stats.iqr(seriesData, nan_policy="omit")
        k = 1.5
        lower = q1 - k * iqr_value
        upper = q3 + k * iqr_value
        outliers = ((dataFrame[col] < lower) | (dataFrame[col] > upper)).sum()
        print(f"{col}: {outliers}")


def removeOutliersIqr(dataFrame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return dataFrame.reset_index(drop=True)
    mask = pd.Series(True, index=dataFrame.index)
    for col in columns:
        seriesData = dataFrame[col].dropna()
        if seriesData.empty:
            continue
        q1 = seriesData.quantile(0.25)
        q3 = seriesData.quantile(0.75)
        iqr_value = stats.iqr(seriesData, nan_policy="omit")
        k = 1.5
        lower = q1 - k * iqr_value
        upper = q3 + k * iqr_value
        mask &= ~((dataFrame[col] < lower) | (dataFrame[col] > upper))
    removed = int((~mask).sum())
    if removed:
        print(f"Panaikino {removed} outliers is training data naudojant IQR filtrus stulpeliam: {columns}.")
    return dataFrame[mask].reset_index(drop=True)


def splitDataset(dataFrame: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    
    trainDf, tempDf = train_test_split(
        dataFrame,
        test_size=0.30,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    valDf, testDf = train_test_split(
        tempDf,
        test_size=0.50,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    if verbose:
        print()
        print(f"Split dydziai: train: {len(trainDf)}, val: {len(valDf)}, test: {len(testDf)}")

    return (
        trainDf.reset_index(drop=True),
        valDf.reset_index(drop=True),
        testDf.reset_index(drop=True),
    )



def computePriceCorrelations(trainDf: pd.DataFrame, continuousCols: list[str]) -> dict[str, float]:
    correlations: dict[str, float] = {}
    print()
    print("Pearsono correleacija su kaina (train set)")
    for col in continuousCols:
        if col not in trainDf:
            continue
        if trainDf[col].dropna().empty:
            continue
        corrValue = trainDf[col].corr(trainDf["price_eur"])
        if pd.isna(corrValue):
            continue
        correlations[col] = corrValue
        print(f"{col}: {corrValue:.3f}")
    print("\nProperty type distribution (train set) helps interpret these correlations qualitatively:")
    print(trainDf["property_type"].value_counts().head())
    return correlations


def encodeCategoricals(dataFrame: pd.DataFrame, categoricalCols: list[str], categoryLevels: dict[str, list[str]]) -> pd.DataFrame:
    encodedParts = []
    for col in categoricalCols:
        categories = categoryLevels.get(col, [])
        catSeries = pd.Categorical(dataFrame[col], categories=categories)
        dummies = pd.get_dummies(catSeries, prefix=col).astype(int)
        encodedParts.append(dummies)
    if encodedParts:
        return pd.concat(encodedParts, axis=1)
    return pd.DataFrame(index=dataFrame.index)


def prepareForMl(trainDf: pd.DataFrame, valDf: pd.DataFrame, testDf: pd.DataFrame, tagFeatureCols: list[str]) -> dict[str, pd.DataFrame]:
    numericCols = [
        "price_eur",
        "bedrooms",
        "bathrooms",
        "indoor_surface_sqm",
        "outdoor_surface_sqm",
        "total_surface",
        "feature_count",
        "description_length",
        "number_of_images",
        "average_brightness",
        "average_contrast",
        "avg_red",
        "avg_green",
        "avg_blue",
    ]

    numericCols = [col for col in numericCols if col in trainDf.columns]
    binaryCols = ["has_pool", "has_sea_view", "has_garage", "has_close_to_town", "has_outdoor_surface"] + tagFeatureCols
    categoricalCols = ["location", "property_type"]
    identifierCols = ["reference"]

    categoryLevels = {
        col: sorted(trainDf[col].dropna().unique().tolist())
        for col in categoricalCols
    }

    numericImputer = SimpleImputer(strategy="median")
    numericImputer.fit(trainDf[numericCols])

    def applyImputer(dataFrame: pd.DataFrame) -> pd.DataFrame:
        copyDf = dataFrame.copy()
        copyDf[numericCols] = numericImputer.transform(copyDf[numericCols])
        return copyDf

    trainImputed = applyImputer(trainDf)
    valImputed = applyImputer(valDf)
    testImputed = applyImputer(testDf)

    columnsToScale = [col for col in numericCols if col != "price_eur"]
    scaler = StandardScaler()
    scaler.fit(trainImputed[columnsToScale])

    def applyScaling(dataFrame: pd.DataFrame) -> pd.DataFrame:
        scaledDf = dataFrame.copy()
        scaledDf[columnsToScale] = scaler.transform(scaledDf[columnsToScale])
        return scaledDf

    trainScaled = applyScaling(trainImputed)
    valScaled = applyScaling(valImputed)
    testScaled = applyScaling(testImputed)

    traceCols = ["property_type_raw", "property_type"]

    def finalizeDataset(dfScaled: pd.DataFrame) -> pd.DataFrame:
        encodedDf = encodeCategoricals(dfScaled, categoricalCols, categoryLevels)
        finalDf = pd.concat(
            [
                dfScaled[identifierCols + traceCols + ["price_eur"]],
                dfScaled[[col for col in numericCols if col != "price_eur"]],
                dfScaled[binaryCols],
                encodedDf,
            ],
            axis=1,
        )
        return finalDf

    return {
        "train": finalizeDataset(trainScaled),
        "val": finalizeDataset(valScaled),
        "test": finalizeDataset(testScaled),
    }

#TESTAVIMUI
def baselineSanityCheck(trainDf: pd.DataFrame, valDf: pd.DataFrame, featureCols: list[str]) -> None:
    if not featureCols:
        print()
        print("Sanity Check")
        return
    print()
    print("Sanity Check")
    model = LinearRegression()
    model.fit(trainDf[featureCols], trainDf["price_eur"])
    valPreds = model.predict(valDf[featureCols])
    mae = float(np.mean(np.abs(valPreds - valDf["price_eur"])))
    rmse = float(np.sqrt(np.mean((valPreds - valDf["price_eur"]) ** 2)))
    print(f"Validation MAE: {mae:,.2f}")
    print(f"Validation RMSE: {rmse:,.2f}")



def main() -> None:
    print("1")
    baseDf = loadProperties(CSV_PATH)
    numericOverviewCols = [
        "price_eur",
        "bedrooms",
        "bathrooms",
        "indoor_surface_sqm",
        "outdoor_surface_sqm",
        "plot_area_sqm",
    ]
    categoricalOverviewCols = ["location", "property_type"]
    print("2")
    describeDataset(baseDf, numericOverviewCols, categoricalOverviewCols)
    print("3")
    textFeatures = extractTextFeatures(baseDf)
    print("4")


    ### DEBUG !!!! ####
    imageFeatures = extractImageFeatures(baseDf)
    dataFrame = (
        baseDf.merge(textFeatures, on="reference", how="left")
        .merge(imageFeatures, on="reference", how="left")
    )


    dataFrame["total_surface"] = dataFrame["indoor_surface_sqm"] + dataFrame["outdoor_surface_sqm"].fillna(0)
    # Price per square meter validation (diagnostic only on full dataset).
    # The actual price-per-sqm filtering will be applied later on the residential/UI-ready subset
    dataFrame["price_per_sqm"] = dataFrame["price_eur"] / dataFrame["total_surface"]
    print("\n=== PRICE PER SQM DEBUG (full dataset, diagnostic) ===")
    print(f"Total properties: {len(dataFrame)}")
    print(f"price_per_sqm NaN: {dataFrame['price_per_sqm'].isna().sum()}")
    print(f"price_per_sqm 0 or negative: {(dataFrame['price_per_sqm'] <= 0).sum()}")
    print("\nPrice per sqm percentiles:")
    for p in [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]:
        val = dataFrame['price_per_sqm'].quantile(p)
        print(f"  {p*100:2.0f}%: €{val:,.0f}/m²")
    too_low = (dataFrame['price_per_sqm'] < 150).sum()
    too_high = (dataFrame['price_per_sqm'] > 10000).sum()
    print(f"\nProperties with <€150/m²: {too_low}")
    print(f"Properties with >€10,000/m²: {too_high}")
    print(f"Price per sqm validation (diagnostic): { (~(dataFrame['price_per_sqm'].isna()) ).sum() } non-NaN entries")
    #NA values kad butu NA
    dataFrame["has_outdoor_surface"] = dataFrame["outdoor_surface_sqm"].notna().astype(int)
    fullCount = len(dataFrame)
    #Residential
    residentialMask = dataFrame["property_type"].isin(RESIDENTIAL_PROPERTY)
    residentialDf = dataFrame[residentialMask].copy()
    residentialCount = len(residentialDf)
    print(f"Residential {residentialCount} is {fullCount} viso saraso (like non-residential).")

    print("5")
    #tag
    tagMatrix, tagFeatureColumns = extractFeatureTags(residentialDf)
    residentialDf = pd.concat([residentialDf, tagMatrix], axis=1)

    drop_unneeded_columns(residentialDf).to_csv(BASE_DIR / "residentialFull.csv", index=False)
    print("Saved residentialFull.csv")

    #Uirequired
    uiReadyMask = residentialDf[REQUIRED_UI_COLUMNS].notna().all(axis=1)
    uiReadyDf = residentialDf[uiReadyMask].copy()
    uiReadyCount = len(uiReadyDf)
    print(f"Eilutes Pries filtravimo: {fullCount}")
    print(f"Po residential filtravimo: {residentialCount}")
    print(f"Po UI filtravimo: {uiReadyCount}")
    # Bedroom-bathroom ratio checks
    uiReadyDf["bed_bath_ratio"] = uiReadyDf["bedrooms"] / uiReadyDf["bathrooms"]
    reasonable_ratio = uiReadyDf["bed_bath_ratio"].between(0.5, 5)
    print(f"Bedroom-bathroom ratio: {reasonable_ratio.sum()}/{len(uiReadyDf)} reasonable ratios")
    # Location standardization metrics
    unique_locations = uiReadyDf["location"].nunique()
    location_counts = uiReadyDf["location"].value_counts()
    print(f"Location standardization: {unique_locations} unique locations, top: {location_counts.head(3).to_dict()}")


    drop_unneeded_columns(uiReadyDf).to_csv(BASE_DIR / "residentialUIReady.csv", index=False)
    print("Saved residentialUIReady.csv")

    # Apply price-per-sqm filtering on the residential/UI-ready subset (safer placement)
    # Only require bounds for listings that have an indoor surface; leave plots or missing surfaces alone.
    uiReadyDf["price_per_sqm"] = uiReadyDf["price_eur"] / uiReadyDf["total_surface"]

    # DEBUG: Add these lines here
    print(f"\n=== DEBUG: PRICE-PER-SQM FILTER ANALYSIS ===")
    print(f"UI-ready properties total: {len(uiReadyDf)}")
    print(f"Properties with indoor_surface_sqm > 0: {(uiReadyDf['indoor_surface_sqm'] > 0).sum()}")
    print(f"Properties with indoor_surface_sqm = 0: {(uiReadyDf['indoor_surface_sqm'] == 0).sum()}")
    print(f"Properties with indoor_surface_sqm NaN: {uiReadyDf['indoor_surface_sqm'].isna().sum()}")
    print(f"Properties with total_surface > 0: {(uiReadyDf['total_surface'] > 0).sum()}")
    print(f"Properties with total_surface = 0: {(uiReadyDf['total_surface'] == 0).sum()}")
    print(f"Properties with total_surface NaN: {uiReadyDf['total_surface'].isna().sum()}")

    if (uiReadyDf['indoor_surface_sqm'] > 0).sum() > 0:
        indoor_props = uiReadyDf[uiReadyDf['indoor_surface_sqm'] > 0]
        print(f"\nPrice-per-sqm range for indoor properties:")
        print(f"  Min: €{indoor_props['price_per_sqm'].min():.0f}/m²")
        print(f"  25%: €{indoor_props['price_per_sqm'].quantile(0.25):.0f}/m²")
        print(f"  Median: €{indoor_props['price_per_sqm'].median():.0f}/m²")
        print(f"  75%: €{indoor_props['price_per_sqm'].quantile(0.75):.0f}/m²")
        print(f"  Max: €{indoor_props['price_per_sqm'].max():.0f}/m²")
        print(f"  Mean: €{indoor_props['price_per_sqm'].mean():.0f}/m²")
        
        # Count how many are outside bounds
        below_lower = (indoor_props['price_per_sqm'] < 100).sum()
        above_upper = (indoor_props['price_per_sqm'] > 10000).sum()
        print(f"\nProperties with price-per-sqm < €100: {below_lower}")
        print(f"Properties with price-per-sqm > €10,000: {above_upper}")
        print(f"Total to be removed by price-per-sqm filter: {below_lower + above_upper}")

    has_indoor_ui = uiReadyDf["indoor_surface_sqm"] > 0
    price_sqm_lower = 100
    price_sqm_upper = 10000
    # Build boolean mask aligned to uiReadyDf index
    valid_price_sqm_ui = pd.Series(True, index=uiReadyDf.index)
    if has_indoor_ui.any():
        indoor_idx = uiReadyDf.index[has_indoor_ui]
        valid_vals = uiReadyDf.loc[indoor_idx, "price_per_sqm"].between(price_sqm_lower, price_sqm_upper)
        valid_price_sqm_ui.loc[indoor_idx] = valid_vals
    removed_price_sqm = int((~valid_price_sqm_ui).sum())
    if removed_price_sqm:
        uiReadyDf = uiReadyDf[valid_price_sqm_ui].copy().reset_index(drop=True)
    print(f"Applied price-per-sqm filter on UI-ready: removed {removed_price_sqm} entries; {len(uiReadyDf)} remain")

    # Advanced cleaning operations
    print("\n=== ADVANCED CLEANING ===")
    
    ### DEBUG ###
    # Delete price-per-sqm outliers
    
    
    
    # Filter out bedroom-bathroom ratio violations
    valid_ratio = uiReadyDf["bed_bath_ratio"].between(0.3, 4)
    uiReadyDf = uiReadyDf[valid_ratio].copy()
    print(f"Removed {sum(~valid_ratio)} bedroom-bathroom ratio violations")
    
    # Standardize location names instead of showing messy variants
    def standardize_location(loc):
        if pd.isna(loc):
            return loc
        loc_str = str(loc).strip()
        # Remove common suffixes and standardize
        loc_str = loc_str.replace("City", "").replace("Town", "").replace("Village", "").strip()
        loc_str = loc_str.split(",")[0].strip()  # Take first part before comma
        loc_str = loc_str.title()  # Capitalize properly
        return loc_str
    
    uiReadyDf["location_standardized"] = uiReadyDf["location"].apply(standardize_location)
    print(f"Standardized {len(uiReadyDf)} location names")
    
    # Show standardization results
    unique_before = uiReadyDf["location"].nunique()
    unique_after = uiReadyDf["location_standardized"].nunique()
    print(f"Location unique values: {unique_before} → {unique_after}")

    # Property type vs surface area boundaries
    surface_rules = {
        "Apartment": (20, 300),
        "Villa": (80, 2000),
        "House": (50, 1500),
        "Townhouse": (60, 800)
    }
    
    valid_surface = pd.Series(True, index=uiReadyDf.index)
    for prop_type, (min_sq, max_sq) in surface_rules.items():
        mask = uiReadyDf["property_type"] == prop_type
        type_mask = (uiReadyDf["indoor_surface_sqm"] >= min_sq) & (uiReadyDf["indoor_surface_sqm"] <= max_sq)
        valid_surface = valid_surface & (~mask | type_mask)
    
    uiReadyDf = uiReadyDf[valid_surface].copy()
    print(f"Removed {sum(~valid_surface)} properties with surface area outside type boundaries")
    
    # Feature consistency: has_pool=1 requires outdoor_surface_sqm > 0
    #should_have_outdoor = uiReadyDf["property_type"].isin(["Villa", "House", "Townhouse"])
    #pool_inconsistency = (uiReadyDf["has_pool"] == 1) & should_have_outdoor & (uiReadyDf["outdoor_surface_sqm"].fillna(0) <= 0)
    #uiReadyDf = uiReadyDf[~pool_inconsistency].copy()
    #print(f"Removed {sum(pool_inconsistency)} properties with pool but no outdoor surface")

    # Cross-feature logical consistency validation
    logical_checks = {
        "bedrooms_without_indoor": (uiReadyDf["bedrooms"] > 0) & (uiReadyDf["indoor_surface_sqm"].isna()),
        "outdoor_without_total": (uiReadyDf["outdoor_surface_sqm"] > 0) & (uiReadyDf["total_surface"].isna()),
        "price_without_surface": (uiReadyDf["price_eur"] > 0) & (uiReadyDf["total_surface"].isna())
    }

    print("\n=== CRITICAL VALIDATIONS ===")
    
    # 1. Price consistency check (€10 vs €10,000,000)
    price_q01 = uiReadyDf["price_eur"].quantile(0.01)
    price_q95 = uiReadyDf["price_eur"].quantile(0.95)
    price_anomalies = (uiReadyDf["price_eur"] < price_q01) | (uiReadyDf["price_eur"] > price_q95)
    print(f"Price anomalies (outside 1-95%): {price_anomalies.sum()} entries")
    uiReadyDf = uiReadyDf[~price_anomalies].copy().reset_index(drop=True)
    price_q01 = uiReadyDf["price_eur"].quantile(0.01)
    # show extremes relative to the 99th percentile (not 95th)
    price_q99 = uiReadyDf["price_eur"].quantile(0.99)
    price_anomalies = (uiReadyDf["price_eur"] < price_q01) | (uiReadyDf["price_eur"] > price_q99)
    # Show extreme examples
    if price_anomalies.sum() > 0:
        print("  Extreme prices found:")
        for idx in uiReadyDf[price_anomalies].nsmallest(3, "price_eur").index:
            print(f"    €{uiReadyDf.loc[idx, 'price_eur']:,.0f} - {uiReadyDf.loc[idx, 'property_type']}")
        for idx in uiReadyDf[price_anomalies].nlargest(3, "price_eur").index:
            print(f"    €{uiReadyDf.loc[idx, 'price_eur']:,.0f} - {uiReadyDf.loc[idx, 'property_type']}")
    
    # 2. Property type vs feature validation
    print("\nProperty type vs feature anomalies:")
    
    # Apartments with huge gardens
    apt_large_outdoor = (uiReadyDf["property_type"] == "Apartment") & (uiReadyDf["outdoor_surface_sqm"] > 100)
    print(f"  Apartments with >100sqm outdoor: {apt_large_outdoor.sum()}")
    
    # Villas/Houses with tiny indoor but large outdoor
    size_mismatch = (uiReadyDf["property_type"].isin(["Villa", "House"])) & \
                    (uiReadyDf["outdoor_surface_sqm"] > uiReadyDf["indoor_surface_sqm"] * 5)
    print(f"  Houses/Villas with outdoor 5x larger than indoor: {size_mismatch.sum()}")
    
    # Plots with bedrooms/bathrooms
    plots_with_rooms = (uiReadyDf["property_type"] == "Plot") & \
                       (uiReadyDf["bedrooms"].notna() | uiReadyDf["bathrooms"].notna())
    print(f"  Plots with bedrooms/bathrooms: {plots_with_rooms.sum()}")
    
    # 3. Image vs property validation
    print("\nImage vs property validation:")
    
    # Properties with 0 images but high price
    no_images_high_price = (uiReadyDf["number_of_images"] == 0) & (uiReadyDf["price_eur"] > 100000)
    print(f"  High price (>€100k) with 0 images: {no_images_high_price.sum()}")
    
    # Plot lands with interior photos (shouldn't have many interior features)
    if "avg_red" in uiReadyDf.columns:
        plots_with_interior = (uiReadyDf["property_type"] == "Plot") & \
                              (uiReadyDf["avg_red"].notna()) & \
                              (uiReadyDf["avg_red"] > 100)  # Bright interior colors
        print(f"  Plots with interior-like photos: {plots_with_interior.sum()}")
    
    # Commercial properties with bedroom photos
    commercial_with_bedroom_photos = (uiReadyDf["property_type"] == "Commercial") & \
                                     (uiReadyDf["avg_red"].between(100, 200)) & \
                                     (uiReadyDf["avg_green"].between(100, 200)) & \
                                     (uiReadyDf["avg_blue"].between(100, 200))
    if "avg_red" in uiReadyDf.columns:
        print(f"  Commercial with residential-like photos: {commercial_with_bedroom_photos.sum()}")

    
    # Actually remove all detected anomalies
    anomalies_to_remove = (
        apt_large_outdoor | 
        size_mismatch | 
        plots_with_rooms | 
        no_images_high_price
    )
    if "avg_red" in uiReadyDf.columns:
        anomalies_to_remove = anomalies_to_remove | plots_with_interior | commercial_with_bedroom_photos

    uiReadyDf = uiReadyDf[~anomalies_to_remove].copy()
    print(f"Removed {anomalies_to_remove.sum()} additional anomaly entries")

    
    # Auto-flag suspicious entries
    #suspicious_mask = price_anomalies | apt_large_outdoor | size_mismatch | plots_with_rooms | no_images_high_price
    #print(f"\nTotal suspicious entries flagged: {suspicious_mask.sum()}")
    #print(f"  ({suspicious_mask.sum()/len(uiReadyDf)*100:.1f}% of dataset)")

    # Recompute logical checks masks on the current uiReadyDf so indices align
    logical_checks = {
        "bedrooms_without_indoor": (uiReadyDf["bedrooms"] > 0) & (uiReadyDf["indoor_surface_sqm"].isna()),
        "outdoor_without_total": (uiReadyDf["outdoor_surface_sqm"] > 0) & (uiReadyDf["total_surface"].isna()),
        "price_without_surface": (uiReadyDf["price_eur"] > 0) & (uiReadyDf["total_surface"].isna()),
    }

    for check_name, check_mask in logical_checks.items():
        # compute fresh mask for the current dataframe and then remove rows
        inconsistencies = int(check_mask.sum()) if hasattr(check_mask, 'sum') else 0
        print(f"Logical check '{check_name}': {inconsistencies} inconsistencies found")
        if inconsistencies:
            uiReadyDf = uiReadyDf[~check_mask].copy().reset_index(drop=True)

    # Simple sanity checks
    print("\n=== SANITY CHECKS ===")
    
    # Price vs surface ratio flags
    uiReadyDf["price_surface_ratio"] = uiReadyDf["price_eur"] / uiReadyDf["total_surface"]
    price_surface_outliers = uiReadyDf["price_surface_ratio"] > uiReadyDf["price_surface_ratio"].quantile(0.99)
    print(f"Price vs surface outliers: {price_surface_outliers.sum()} entries above 99th percentile")
    
    # Bedroom count vs property type validation
    for prop_type in ["Apartment", "House", "Villa"]:
        if prop_type in uiReadyDf["property_type"].values:
            type_mask = uiReadyDf["property_type"] == prop_type
            max_bedrooms = uiReadyDf.loc[type_mask, "bedrooms"].max()
            print(f"{prop_type} max bedrooms: {max_bedrooms}")
    
    # Location name clustering
    location_variants = {}
    for loc in uiReadyDf["location"].unique():
        if pd.isna(loc):
            continue
        base_name = str(loc).split(",")[0].strip().lower()
        location_variants.setdefault(base_name, []).append(loc)
    
    multi_variant_locations = {k: v for k, v in location_variants.items() if len(v) > 1}
    print(f"Location name clusters: {len(multi_variant_locations)} base names with multiple variants")
    for base, variants in list(multi_variant_locations.items())[:3]:
        print(f"  '{base}': {variants}")
    
    # Automatic outlier visualization reports
    outlier_cols = ["price_eur", "indoor_surface_sqm", "bedrooms", "bathrooms"]
    for col in outlier_cols:
        if col in uiReadyDf.columns:
            q1 = uiReadyDf[col].quantile(0.25)
            q3 = uiReadyDf[col].quantile(0.75)
            iqr = q3 - q1
            outliers = ((uiReadyDf[col] < (q1 - 1.5 * iqr)) | (uiReadyDf[col] > (q3 + 1.5 * iqr))).sum()
            print(f"{col} IQR outliers: {outliers} entries")

    # Duplicate detection rates (conservative): group by key+surface bin, only drop when
    # group members have similar prices (low relative price spread). Keeps best row per group.
    duplicate_cols = ["location_standardized", "property_type", "bedrooms", "bathrooms"]
    # Surface group in 10 sqm bins; use -1 for missing surfaces so they don't mix with numeric bins
    surface_vals = uiReadyDf["indoor_surface_sqm"].fillna(-1)
    uiReadyDf["surface_group"] = (surface_vals // 10).astype(int) * 10

    keep_mask = pd.Series(True, index=uiReadyDf.index)
    grouped = uiReadyDf.groupby(duplicate_cols + ["surface_group"], dropna=False)
    removed_dup_count = 0
    for _, group in grouped:
        if len(group) <= 1:
            continue
        # If prices are similar (relative std dev <= 0.20) consider duplicates
        median_price = group["price_eur"].median()
        if pd.isna(median_price) or median_price == 0:
            continue
        price_std = group["price_eur"].std(ddof=0)
        rel_spread = price_std / median_price if price_std and median_price else 0
        if rel_spread <= 0.25:
            # choose best record to keep: prefer more images, then non-null indoor_surface, then highest price
            best_idx = group["number_of_images"].fillna(0).idxmax()
            # mark other indices for removal
            to_drop = [i for i in group.index if i != best_idx]
            keep_mask.loc[to_drop] = False
            removed_dup_count += len(to_drop)

    if removed_dup_count:
        uiReadyDf = uiReadyDf[keep_mask].copy().reset_index(drop=True)
    print(f"Duplicate detection: {removed_dup_count} potential duplicates removed (conservative) ")
    
    statsCols = ["bedrooms", "bathrooms", "indoor_surface_sqm", "outdoor_surface_sqm"]
    print(uiReadyDf[statsCols].describe().transpose())
    ensureFiguresDir()
    for col in ["bedrooms", "bathrooms", "indoor_surface_sqm"]:
        plt.figure(figsize=(6, 4))
        uiReadyDf[col].dropna().hist(bins=30, color="skyblue", edgecolor="black")
        plt.title(f"UI-paruosta {col} histogram")
        plt.xlabel(col)
        plt.ylabel("Kiekis")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"uiParuosta{col}Hist.png")
        plt.close()
    plt.figure(figsize=(6, 4))
    uiReadyDf["property_type"].value_counts().plot(kind="bar", color="teal", edgecolor="black")
    plt.title("UI-paruosta property Kiekis")
    plt.xlabel("Property type")
    plt.ylabel("Kiekis")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "uiReadyPropertyTypeBar.png")
    plt.close()

    #Train/Val/Test
    uiTrainRaw, uiValRaw, uiTestRaw = splitDataset(uiReadyDf, verbose=False)


    print(f"UI padalinam i: train: {len(uiTrainRaw)}, val: {len(uiValRaw)}, test: {len(uiTestRaw)}")
    for splitName, splitDf in zip(
        ["train", "val", "test"],
        [uiTrainRaw, uiValRaw, uiTestRaw],
    ):
        outputPath = BASE_DIR / f"uiReady{splitName}.csv"
        drop_unneeded_columns(splitDf).to_csv(outputPath, index=False)
        print(f"Saved {outputPath} ().")

    print("\nGrafai")
    print("6")
    visualAfterDf = removeOutliersIqr(uiReadyDf, ["price_eur", "indoor_surface_sqm"])
    histColumns = ["price_eur", "indoor_surface_sqm", "bedrooms", "bathrooms"]
    print("7")
    plotHistogramsBeforeAfter(uiReadyDf, visualAfterDf, histColumns)
    print("8")
    plotBoxplotsBeforeAfter(uiReadyDf, visualAfterDf, ["price_eur", "indoor_surface_sqm"])
    print("9")
    plotCorrelationHeatmaps(uiReadyDf, visualAfterDf, histColumns)  


    logDataQuality(uiReadyDf, numericOverviewCols + ["total_surface"])

    trainDf, valDf, testDf = uiTrainRaw, uiValRaw, uiTestRaw
    
    trainDf = removeOutliersIqr(trainDf, ["price_eur", "indoor_surface_sqm"])
    correlations = computePriceCorrelations(trainDf, CONTINUOUS_FEATURES)
    keptContinuous = [col for col, corr in correlations.items() if abs(corr) >= 0.1]
    processedSplits = prepareForMl(trainDf, valDf, testDf, tagFeatureColumns)
    baselineFeatureCols = [
        col for col in keptContinuous if col in processedSplits["train"].columns and col != "price_eur"
    ]
    baselineSanityCheck(processedSplits["train"], processedSplits["val"], baselineFeatureCols)
    # Feature engineering quality scores
    feature_coverage = processedSplits["train"].notna().mean()
    high_coverage = (feature_coverage > 0.8).sum()
    print(f"Feature engineering: {high_coverage}/{len(feature_coverage)} features with >80% coverage")
    for splitName, splitDf in processedSplits.items():
        outputPath = BASE_DIR / f"processed_{splitName}.csv"
        drop_unneeded_columns(splitDf).to_csv(outputPath, index=False)
        print(f"Saved {outputPath}")


if __name__ == "__main__":
    main()
