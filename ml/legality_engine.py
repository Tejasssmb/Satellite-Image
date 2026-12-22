"""
Regulatory Compliance, Legality Assessment, and Evidentiary Audit Engine.
Evaluates observed changes against statutory buffer guidelines (National Green Tribunal,
State Wetland & Lake Conservation Acts, Eco-Sensitive Zones) with disciplined legal safeguards.
"""

from typing import Dict, List, Any, Optional


COMPLIANCE_CATEGORIES = {
    1: "No apparent regulatory conflict identified",
    2: "Potential regulatory concern",
    3: "Activity within a restricted or protected area",
    4: "Possible unauthorized land-use conversion",
    5: "Insufficient evidence to determine compliance",
    6: "Requires official verification"
}

LEGAL_DISCLAIMER = (
    "NOTICE: This assessment represents an automated geospatial risk analysis and evidentiary pointer "
    "derived from optical satellite observations and spatial zoning guidelines. It does NOT constitute a "
    "formal judicial determination, cadastral verdict, or allegation of statutory violation. Ground-truth "
    "survey verification and review of competent revenue authority permits are required prior to any regulatory action."
)


def evaluate_regulatory_compliance(
    etiology_result: Dict[str, Any],
    spatial_zoning: Dict[str, Any],
    spectral_metrics: Dict[str, Any],
    change_magnitude: float,
    anomaly_boxes: List[Dict[str, Any]],
    image_quality: Dict[str, Any] = None
) -> Dict[str, Any]:
    """
    Synthesize multi-source environmental, physical, and spatial evidence to produce a
    disciplined, evidence-based compliance category and detailed regulatory audit trail.

    - Separates physical change from legal culpability.
    - Requires confirmed anthropogenic evidence before assigning unauthorized land-use conversion.
    - Accurately reports missing or unverified water features without inventing buffers.
    - Handles conflicting or low-confidence evidence with explicit official verification status.
    """
    # 1. Quality / Cloud screening check
    if image_quality:
        cloud_pct = image_quality.get("cloud_cover", 0.0)
        is_blurry = image_quality.get("is_blurry", False)
        if cloud_pct > 65.0 or (is_blurry and change_magnitude < 0.04):
            return {
                "category_id": 5,
                "category_name": COMPLIANCE_CATEGORIES[5],
                "risk_level": "indeterminate",
                "risk_badge": "INSUFFICIENT_EVIDENCE",
                "color_code": "#7f8c8d",
                "confidence_score": 0.40,
                "rationale": "High atmospheric cloud obscuration or optical blur prevents conclusive boundary delineation.",
                "evidence_summary": [
                    f"Atmospheric cloud fraction: {cloud_pct:.1f}%",
                    f"Optical blur detected: {is_blurry}"
                ],
                "applicable_statute": "None (Assessment Deferred)",
                "statutory_buffer_meters": None,
                "observed_setback_meters": None,
                "waterbody_compliance_status": "insufficient_quality",
                "recommended_action": "Acquire clear cloud-screened optical scene or SAR Sentinel-1 microwave data.",
                "disclaimer": LEGAL_DISCLAIMER
            }

    # 2. Extract key spatial and etiology indicators
    top_etiology = etiology_result.get("primary_etiology", "Undetermined Dynamic")
    etiology_idx = etiology_result.get("etiology_class_index", 0)
    is_anthropogenic = etiology_result.get("is_anthropogenic", False)
    is_natural = etiology_result.get("is_natural", True)
    confidence = etiology_result.get("confidence_score", 0.70)
    is_uncertain = etiology_result.get("uncertainty_flag", False) or confidence < 0.45

    nearest_wb = spatial_zoning.get("nearest_waterbody")  # May be None!
    forest_zone = spatial_zoning.get("forest_reserve") or {}
    waterbody_status = spatial_zoning.get("waterbody_status", "not_verified")

    if nearest_wb:
        wb_dist = nearest_wb.get("distance_meters")
        wb_statutory_buf = nearest_wb.get("statutory_buffer_threshold_meters")
        wb_name = nearest_wb.get("name")
        is_inside_water_buffer = nearest_wb.get("is_inside_riparian_buffer") is True
        riparian_compliance = nearest_wb.get("compliance_status", "outside_buffer")
    else:
        wb_dist = None
        wb_statutory_buf = None
        wb_name = None
        is_inside_water_buffer = False
        riparian_compliance = "no_verified_feature_available"

    is_inside_forest = forest_zone.get("is_inside_reserve_forest") is True
    forest_name = forest_zone.get("forest_name")

    built_trend = spectral_metrics.get("built_up", {}).get("urbanization_trend", "stable")
    new_impervious = spectral_metrics.get("built_up", {}).get("new_impervious_pct", 0.0)
    browning_pct = spectral_metrics.get("vegetation", {}).get("browning_extent_pct", 0.0)

    # 3. Decision Matrix
    # Case A: Activity inside designated reserve forest or eco-sensitive conservation zone
    if is_inside_forest and is_anthropogenic and (new_impervious > 2.0 or browning_pct > 5.0):
        category_id = 3
        risk_level = "critical"
        risk_badge = "RESTRICTED_AREA_ACTIVITY"
        color_code = "#c0392b"
        rationale = (
            f"Ground alterations (canopy loss {browning_pct}% / built structure {new_impervious}%) detected within the "
            f"geographical perimeter of {forest_name or 'Designated Forest Reserve'}."
        )
        applicable_statute = "Forest (Conservation) Act, 1980 & Environment (Protection) Act, 1986"
        action = "Issue formal advisory for joint ground-truthing with Forest Department Range Officer."

    # Case B: Anthropogenic activity within verified statutory waterbody / riparian buffer
    elif is_inside_water_buffer and is_anthropogenic and (new_impervious > 2.0 or change_magnitude > 0.05):
        category_id = 2
        risk_level = "high_concern"
        risk_badge = "RIPARIAN_BUFFER_ENCROACHMENT"
        color_code = "#d35400"
        dist_str = f"{wb_dist:.1f}m" if wb_dist is not None else "undetermined distance"
        buf_str = f"{wb_statutory_buf}m" if wb_statutory_buf is not None else "standard"
        rationale = (
            f"Anthropogenic disturbance detected {dist_str} from {wb_name or 'verified waterbody'}, "
            f"intersecting the {buf_str} statutory riparian buffer threshold."
        )
        applicable_statute = nearest_wb.get("statutory_rule_authority") or "National Green Tribunal (NGT) Directive OA 222/2014 & Wetland Rules, 2017"
        action = "Conduct on-site demarcation of buffer boundary by Tahsildar / Minor Irrigation Engineer."

    # Case C: Possible unauthorized land-use conversion (Requires confirmed anthropogenic etiology + significant built-up growth)
    elif is_anthropogenic and built_trend == "expanding" and new_impervious >= 4.0 and change_magnitude > 0.08:
        category_id = 4
        risk_level = "moderate_concern"
        risk_badge = "POSSIBLE_UNAUTHORIZED_CONVERSION"
        color_code = "#f39c12"
        rationale = (
            f"Optical proxy indicates expanding impervious surface ({new_impervious}%) on zoned Agricultural/Rural land. "
            "Requires cross-referencing with local Planning Authority Change of Land Use (CLU) records."
        )
        applicable_statute = "Karnataka Land Revenue Act (Section 95) & Town Planning Development Control Regulations"
        action = "Cross-reference local Urban Planning Authority approvals and change of land use sanctions."

    # Case D: Natural environmental dynamics (Drought, Seasonal Phenology, Flood Inundation, Greening)
    elif is_natural or not is_anthropogenic or change_magnitude < 0.03:
        category_id = 1
        risk_level = "nominal"
        risk_badge = "NO_REGULATORY_CONFLICT"
        color_code = "#27ae60"
        rationale = (
            f"Detected surface variations are consistent with {top_etiology.lower()}. "
            "No unauthorized anthropogenic encroachment or statutory buffer infringement observed."
        )
        applicable_statute = "Compliant with Land-Use Zoning Guidelines"
        action = "Routine environmental monitoring; no regulatory intervention required."

    # Case E: Conflicting signals or low confidence requiring field verification
    else:
        category_id = 6
        risk_level = "verification_needed"
        risk_badge = "REQUIRES_OFFICIAL_VERIFICATION"
        color_code = "#2980b9"
        rationale = (
            f"Surface reflectance delta observed (magnitude {change_magnitude:.1%}), but multi-sensor evidence "
            "does not conclusively distinguish permitted agricultural grading from early construction."
        )
        applicable_statute = "Municipal / Panchayati Raj Planning Regulations"
        action = "Inspect regional revenue survey records and dispatch field surveyor."

    # Compile evidentiary breakdown
    wb_evidence_str = (
        f"Nearest Watercourse: {wb_name} at {wb_dist:.1f} meters ({riparian_compliance})"
        if nearest_wb and wb_dist is not None else
        "Nearest Watercourse: No verified water feature within analyzed radius (riparian buffer not applicable)"
    )
    buf_evidence_str = (
        f"Statutory Buffer Requirement: {wb_statutory_buf} meters"
        if wb_statutory_buf is not None else
        "Statutory Buffer Requirement: Not applicable / No verified local feature"
    )

    evidence_items = [
        f"Primary Etiology: {top_etiology} ({etiology_result.get('regime_category', 'Natural')})",
        f"Etiology Model Confidence: {confidence:.1%}",
        f"Change Extent: {change_magnitude:.2%} of monitored parcel",
        wb_evidence_str,
        buf_evidence_str,
        f"Vegetation Dynamic: {spectral_metrics.get('vegetation', {}).get('canopy_trend', 'stable')} (VARI delta: {spectral_metrics.get('vegetation', {}).get('delta_vari_mean', 0.0)})",
        f"Built-up Dynamic: {built_trend} (New impervious proxy: {new_impervious}%)",
        f"Identified Anomaly Clusters: {len(anomaly_boxes)} distinct georeferenced zones"
    ]

    return {
        "category_id": category_id,
        "category_name": COMPLIANCE_CATEGORIES[category_id],
        "risk_level": risk_level,
        "risk_badge": risk_badge,
        "color_code": color_code,
        "confidence_score": round(confidence, 4),
        "rationale": rationale,
        "evidence_summary": evidence_items,
        "applicable_statute": applicable_statute,
        "statutory_buffer_meters": wb_statutory_buf,
        "observed_setback_meters": round(wb_dist, 1) if wb_dist is not None else None,
        "waterbody_compliance_status": riparian_compliance,
        "recommended_action": action,
        "disclaimer": LEGAL_DISCLAIMER
    }
