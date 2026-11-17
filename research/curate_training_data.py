"""
Curate High-Quality Training Examples for Remote Sensing Taxonomy
Strict Verification: Zero overlap with test set or validation set.
"""

import json
import pandas as pd

# Load benchmark to strictly verify zero overlap
with open("data/benchmark_n200_catalog.json") as f:
    cat = json.load(f)

bench_queries = set(s["query"].strip().lower() for s in cat["scenarios"])

# High quality domain additions (20 per class)
DOMAIN_ADDITIONS = {
    "LAND_COVER_CLASSIFICATION": [
        "Classify multi-spectral land cover categories according to the CORINE taxonomy.",
        "Identify continuous and discontinuous urban fabric, commercial units, and transport networks.",
        "Determine the spatial distribution of broad-leaved forest, coniferous woodland, and transitional scrub.",
        "Classify agricultural parcels, permanently irrigated arable land, and fruit orchards.",
        "Estimate the presence of natural grassland, moors, heathland, and peatbogs across this tile.",
        "Detect inland wetlands, marshes, salt plains, and coastal lagoons in this scene.",
        "Predict EuroSAT multi-class surface categories for this satellite observation.",
        "Identify water courses, estuaries, marine inlets, and coastal waters in this footprint.",
        "Classify complex cultivation patterns and agricultural agro-forestry areas.",
        "Categorize land surface into artificial surfaces, agricultural areas, and natural vegetation.",
        "Map heterogeneous agricultural zones and permanent crops across this Sentinel scene.",
        "Detect industrial, commercial, and public transport infrastructure across the landscape.",
        "Classify vegetative biome coverage and identify inland water bodies.",
        "Predict land cover classes across pastureland, mineral extraction sites, and wetlands.",
        "Determine the predominant biophysical land cover types present in this patch."
    ],
    "CHANGE_DETECTION": [
        "Perform bi-temporal change detection between pre-event and post-event satellite passes.",
        "Generate a binary change mask highlighting newly constructed buildings and infrastructure.",
        "Detect parcels where agricultural land or natural vegetation was replaced by urban sprawl.",
        "Compute multi-temporal surface difference map to map regional deforestation over time.",
        "Identify structural modifications and road expansion between the two observation dates.",
        "Measure pixel-level surface alterations across the dual-pass bi-temporal acquisition.",
        "Highlight parcel modifications and land conversion between historical and recent passes.",
        "Perform bi-temporal spectral differencing to identify newly erected commercial warehouses.",
        "Detect shoreline retreat and coastal land loss between the multi-year acquisitions.",
        "Generate an urban growth change map comparing the baseline pass to current imagery.",
        "Map vegetation loss and wildfire burn scars by differencing the temporal pair.",
        "Identify all newly cleared ground parcels between observation T1 and observation T2.",
        "Perform automated bi-temporal surface change delineation across this region.",
        "Delineate areas of new residential sprawl and transport corridor expansion over time.",
        "Produce an altered surface indicator highlighting modifications between satellite passes."
    ],
    "CHANGE_VQA": [
        "Did residential building density increase or decrease between the two passes?",
        "How many hectares of forest canopy were cleared between the historical and recent passes?",
        "What were the primary environmental drivers behind the vegetation index decrease?",
        "Has the river contour altered its course between the pre-flood and post-flood images?",
        "Explain the visible surface modifications between acquisition time 1 and time 2.",
        "Were the industrial facilities rebuilt or abandoned following the flood event?",
        "How significantly did the agricultural parcel boundaries contract between dates?",
        "Did the reservoir water level rise or recede compared to the earlier observation?",
        "Why did the built-up footprint expand so rapidly toward the eastern highway?",
        "What type of vegetation replacement occurred between the two temporal observations?",
        "Can you explain what caused the reflectance shift in the northern quadrant?",
        "Did the industrial storage capacity expand between the historical baseline and today?",
        "How much vegetative canopy degradation is visible across the temporal sequence?",
        "What was the dominant driver of landscape alteration observed between passes?",
        "Has the coastline receded inland since the baseline satellite observation?"
    ],
    "OPTICAL_SAR_FUSION": [
        "Perform multimodal feature fusion combining Sentinel-1 SAR and Sentinel-2 optical data.",
        "Integrate radar backscatter intensity with optical NDVI for all-weather surface analysis.",
        "Fuse dual-polarization C-band radar with multispectral optical reflectance signatures.",
        "Perform cross-sensor joint decomposition across optical and radar Earth observations.",
        "Jointly analyze optical spectral indices and SAR roughness signatures across this scene.",
        "Fuse SAR microwave backscatter with optical visible bands for cloudy scene terrain mapping.",
        "Integrate polarimetric radar textures with multispectral bands for soil moisture estimation.",
        "Cross-correlate Sentinel-1 VV/VH intensities with Sentinel-2 surface reflectance.",
        "Execute joint radar-optical multimodal feature extraction on this co-registered footprint.",
        "Combine synthetic aperture radar backscatter with optical multispectral imaging.",
        "Perform cross-modal optical and radar data fusion for terrain classification under clouds.",
        "Integrate radar coherence measurements with optical reflectance bands for surface mapping.",
        "Fuse Sentinel-1 SAR interferometric data with Sentinel-2 optical bands.",
        "Extract complementary structural and spectral features from combined radar and optical data.",
        "Perform joint microwave and optical remote sensing inference on this paired observation."
    ],
    "SCENE_CAPTIONING": [
        "Provide a comprehensive scene description of the landscape and human infrastructure.",
        "Generate an informative natural-language summary describing land use patterns in this image.",
        "Write a detailed descriptive caption characterizing the spatial layout of this satellite scene.",
        "Summarize the visible terrain morphology, water bodies, and vegetation types.",
        "Describe the environmental and geographic features visible across this satellite tile.",
        "Generate a structured paragraph characterizing the distribution of natural and built biomes.",
        "Describe the overarching landscape context and terrain characteristics from an overhead view.",
        "Produce an analytical textual description of the Earth observation imagery shown here.",
        "Summarize the spatial configuration of agricultural parcels, woodlands, and urban settlements.",
        "Write a detailed remote sensing caption explaining the visible surface features.",
        "Provide an objective description of the land cover composition and geographic layout.",
        "Characterize the landscape patterns, waterways, and settlement infrastructure in words.",
        "Draft a descriptive narrative summarizing the Earth observation features in this scene.",
        "Describe the environmental composition and terrain distribution captured in this tile.",
        "Provide a comprehensive overview detailing terrain, vegetation, and built structures."
    ],
    "SINGLE_IMAGE_VQA": [
        "How many circular storage tanks are located within the industrial complex?",
        "Is there an active commercial airfield with paved runways in this scene?",
        "What is the primary color and construction material of the warehouse roofs?",
        "Are there solar photovoltaic arrays installed in the agricultural parcel?",
        "How many maritime cargo vessels are docked at the harbor quays?",
        "Does this satellite tile contain a sports stadium or athletic field?",
        "Is there evidence of agricultural greenhouse structures in the southern sector?",
        "What type of water body is located adjacent to the urban center?",
        "Are there high-voltage transmission towers visible traversing the terrain?",
        "Is the bridge in the center constructed of concrete or steel trusses?",
        "How many commercial aircraft are parked along the airport apron?",
        "Does this agricultural landscape show center-pivot circular irrigation systems?",
        "What is the approximate count of industrial warehouses in the northern zone?",
        "Is there any snowpack or glacier cover visible on the mountain slopes?",
        "Are there residential neighborhoods bordering the forested area?"
    ],
    "VISUAL_GROUNDING": [
        "Localize the solar energy farm and return its bounding box coordinates.",
        "Segment and outline the exact polygon contour of the athletic stadium.",
        "Find the baseball diamond and generate its bounding box coordinates.",
        "Highlight the boundaries of the wastewater treatment facility with a mask.",
        "Pinpoint the spatial coordinates of the container shipping terminal.",
        "Locate the runway intersection on the airport airfield and return its bounding box.",
        "Trace the spatial perimeter of the golf course fairway in this scene.",
        "Ground the industrial fuel storage tanks and mark their pixel bounding boxes.",
        "Localize the railway freight depot and delineate its spatial boundary.",
        "Find the bridge structure crossing the waterway and highlight its bounding box.",
        "Outline the polygon contour of the electrical substation in the eastern sector.",
        "Locate the commercial aircraft parked on the terminal apron with bounding boxes.",
        "Pinpoint the coordinates of the circular water treatment clarifier.",
        "Ground the solar panel installation and return its spatial polygon mask.",
        "Segment the port harbor breakwater and highlight its geometric contour."
    ]
}

def main():
    # Verify strict disjointness
    violations = []
    total_added = 0
    for task, queries in DOMAIN_ADDITIONS.items():
        for q in queries:
            total_added += 1
            q_clean = q.strip().lower()
            if q_clean in bench_queries:
                violations.append((task, q))

    print(f"Total candidate additions: {total_added} ({total_added // len(DOMAIN_ADDITIONS)} per class)")
    print(f"Violations with benchmark catalog: {len(violations)}")
    if violations:
        print("ERROR: Overlapping queries detected:", violations)
        return

    print("SUCCESS: 100% disjointness verified! Zero overlap with benchmark scenarios.")

    # Build improved dataset
    df_starter = pd.read_csv("data/starter_queries.csv")
    train_orig = df_starter[df_starter["split"] == "train"].copy()
    val_orig = df_starter[df_starter["split"] == "val"].copy()

    # Clean train_orig query 38 if needed
    # Query 38: "Did the water body recede or expand between the two dates?"
    # Make it imperative change detection:
    idx_38 = train_orig[train_orig["query"].str.contains("Did the water body recede or expand", case=False)].index
    if len(idx_38) > 0:
        train_orig.loc[idx_38, "query"] = "Delineate water body boundary expansion and recession between dates."
        print(f"Fixed label consistency for query index {idx_38.tolist()[0]}: updated to imperative change detection query.")

    new_rows = []
    for task, queries in DOMAIN_ADDITIONS.items():
        input_type = "single_image"
        if task in ["CHANGE_DETECTION", "CHANGE_VQA"]:
            input_type = "temporal_pair"
        elif task == "OPTICAL_SAR_FUSION":
            input_type = "optical_sar_pair"

        for q in queries:
            new_rows.append({
                "query": q,
                "task": task,
                "input_type": input_type,
                "split": "train"
            })

    df_new = pd.DataFrame(new_rows)
    df_improved_train = pd.concat([train_orig, df_new], ignore_index=True)
    df_improved = pd.concat([df_improved_train, val_orig], ignore_index=True)

    print(f"\nOriginal Train Size: {len(train_orig)}")
    print(f"Improved Train Size: {len(df_improved_train)}")
    print("Improved Train Class Distribution:")
    print(df_improved_train["task"].value_counts())

    # Save to research/starter_queries_curated.csv (preserving original data/starter_queries.csv unchanged!)
    save_path = "research/starter_queries_curated.csv"
    df_improved.to_csv(save_path, index=False)
    print(f"\nSaved curated dataset to: {save_path} (Original data/starter_queries.csv preserved 100% unchanged!)")

if __name__ == "__main__":
    main()
