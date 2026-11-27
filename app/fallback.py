"""Deterministic rule-based fallback advisory used when Gemini is unavailable."""

from app.schemas import (
    ActionItem,
    AirQualityMeasurement,
    CommuteMode,
    GeminiAdvisoryOutput,
    HouseholdProfile,
    LocationInfo,
)

OFFLINE_NOTICE = "Showing offline guidance because the AI service is unavailable"


def _vulnerable_group_label(profile: HouseholdProfile) -> str:
    groups: list[str] = []
    if profile.kids:
        groups.append("children")
    if profile.seniors:
        groups.append("seniors")
    if profile.respiratory_condition:
        groups.append("members with respiratory conditions")
    if not groups:
        return "your household"
    if len(groups) == 1:
        return groups[0]
    return ", ".join(groups[:-1]) + f" and {groups[-1]}"


def _commute_morning_action(commute_mode: CommuteMode) -> ActionItem:
    mapping = {
        CommuteMode.CAR: ActionItem(
            action="Set car/cab AC to cabin recirculation mode on busy roads and ensure the cabin air filter is clean.",
            why="Cabin recirculation and a well-maintained cabin filter prevent concentrated roadside PM2.5 and diesel fumes from entering the passenger cabin.",
            impact_type="health",
        ),
        CommuteMode.TWO_WHEELER: ActionItem(
            action="Wear a well-fitted N95/FFP2 mask throughout your ride and switch off the engine at red lights to avoid idling.",
            why="N95 filtration blocks fine traffic PM2.5 inhalation while no-idling avoids unnecessary tailpipe emissions at intersections.",
            impact_type="both",
        ),
        CommuteMode.PUBLIC_TRANSIT: ActionItem(
            action="Wait inside covered metro-station concourses rather than roadside curbs and wear a well-fitted N95/FFP2 mask during transit.",
            why="Metro-station concourses reduce direct roadside diesel exposure and an N95 mask filters fine airborne PM2.5 during your commute.",
            impact_type="health",
        ),
        CommuteMode.WALK: ActionItem(
            action="Use low-traffic residential or tree-lined side streets away from arterial corridors for your morning walk.",
            why="Low-traffic routes cut exposure to tailpipe PM2.5 and road dust while keeping your travel zero-emission.",
            impact_type="both",
        ),
        CommuteMode.CYCLE: ActionItem(
            action="Cycle along low-traffic neighborhood lanes or greenways away from major intersections.",
            why="Low-traffic routes lower deep particulate inhalation while maintaining zero tailpipe emissions.",
            impact_type="both",
        ),
        CommuteMode.WORK_FROM_HOME: ActionItem(
            action="Keep exterior doors closed during morning rush hour and defer non-essential local errands until midday.",
            why="Blocks morning inversion pollutants from drifting indoors and avoids peak-hour traffic exposure.",
            impact_type="both",
        ),
    }
    return mapping[commute_mode]


def _commute_sustainable_action(commute_mode: CommuteMode) -> ActionItem:
    mapping = {
        CommuteMode.CAR: ActionItem(
            action="Switch solo car trips to metro, city bus, or a 3-person carpool today.",
            why="Replaces high per-passenger tailpipe PM2.5 and NOx emissions with shared lower-emission transit.",
            impact_type="emission",
        ),
        CommuteMode.TWO_WHEELER: ActionItem(
            action="Use metro or electric bus instead of two-wheeler rides on congested corridors.",
            why="Cuts evaporative/tailpipe hydrocarbon emissions and shields riders from direct exhaust inhalation.",
            impact_type="both",
        ),
        CommuteMode.PUBLIC_TRANSIT: ActionItem(
            action="Continue using metro or electric buses and combine errands into a single trip.",
            why="Consolidating trips avoids extra cold-start emissions and keeps per-trip transport footprint low.",
            impact_type="emission",
        ),
        CommuteMode.WALK: ActionItem(
            action="Choose shaded side-streets away from arterial traffic for essential walking errands.",
            why="Maintains zero-emission mobility while reducing direct roadside PM2.5 and diesel exhaust exposure.",
            impact_type="both",
        ),
        CommuteMode.CYCLE: ActionItem(
            action="Use low-traffic residential lanes for short rides and shift longer trips to metro.",
            why="Preserves zero tailpipe emissions while avoiding heavy breathing alongside high-emission traffic.",
            impact_type="both",
        ),
        CommuteMode.WORK_FROM_HOME: ActionItem(
            action="Batch neighborhood deliveries and keep remote meetings instead of driving out.",
            why="Avoids unnecessary vehicle kilometers traveled, preventing additional urban PM2.5 and CO2 emissions.",
            impact_type="emission",
        ),
    }
    return mapping[commute_mode]


def build_fallback_advisory(
    location: LocationInfo,
    air_quality: AirQualityMeasurement,
    profile: HouseholdProfile,
) -> GeminiAdvisoryOutput:
    """Build a tailored, rule-based advisory from measured Open-Meteo data and household profile."""
    level = air_quality.aqi_level_number
    sensitive = profile.kids or profile.seniors or profile.respiratory_condition
    audience = _vulnerable_group_label(profile)
    high_pollution = level >= 4
    moderate_sensitive = level == 3

    if high_pollution:
        verdict = (
            f"Measured air quality in {location.city} is {air_quality.aqi_level_label} "
            f"(US AQI {air_quality.aqi}). Limit outdoor exertion for {audience} and prioritize indoor filtration."
        )
    elif moderate_sensitive:
        verdict = (
            f"Measured air quality in {location.city} is {air_quality.aqi_level_label} "
            f"(US AQI {air_quality.aqi}). Take extra precautions for {audience} during peak traffic hours."
        )
    else:
        verdict = (
            f"Measured air quality in {location.city} is {air_quality.aqi_level_label} "
            f"(US AQI {air_quality.aqi}). Normal outdoor routines are suitable with low-emission travel habits."
        )

    morning_actions: list[ActionItem] = []
    if high_pollution or (moderate_sensitive and sensitive):
        morning_actions.append(
            ActionItem(
                action=f"Keep outdoor exercise and play indoors for {audience} between 6 AM and 10 AM.",
                why="Morning temperature inversion traps fine PM2.5 close to the ground, raising lung deposition during deep breathing.",
                impact_type="health",
            )
        )
    else:
        morning_actions.append(
            ActionItem(
                action="Schedule outdoor walks or school commutes along quieter, tree-lined streets.",
                why="Tree cover and lower traffic density reduce inhaled roadside particulate matter during morning travel.",
                impact_type="health",
            )
        )

    morning_actions.append(_commute_morning_action(profile.commute_mode))

    afternoon_actions: list[ActionItem] = []
    if high_pollution:
        afternoon_actions.append(
            ActionItem(
                action="Keep exterior windows closed and run only brief, targeted ventilation if indoor air feels stale.",
                why="Even with afternoon mixing, elevated ambient PM2.5 can rapidly degrade indoor air quality.",
                impact_type="health",
            )
        )
    else:
        afternoon_actions.append(
            ActionItem(
                action="Open opposite windows for 20 to 30 minutes between 1 PM and 4 PM for cross-ventilation.",
                why="Afternoon boundary-layer mixing dilutes outdoor particulates and flushes indoor CO2 and cooking fumes.",
                impact_type="health",
            )
        )
    afternoon_actions.append(
        ActionItem(
            action="Complete essential outdoor errands mid-afternoon rather than during dusk traffic.",
            why="Avoids peak evening congestion emissions and lowers cumulative particulate inhalation.",
            impact_type="both",
        )
    )

    evening_actions: list[ActionItem] = [
        ActionItem(
            action="Close balcony doors and roadside windows before 5:30 PM as evening traffic builds.",
            why="Blocks evening rush-hour exhaust and cooling-air pollution accumulation from entering sleeping areas.",
            impact_type="health",
        ),
        ActionItem(
            action="Run the kitchen exhaust fan or crack a kitchen window while frying or tempering spices.",
            why="Captures indoor cooking aerosols and ultrafine particles before they spread to bedrooms.",
            impact_type="health",
        ),
    ]

    indoor_tips: list[ActionItem] = []
    if profile.purifier:
        indoor_tips.append(
            ActionItem(
                action="Run your HEPA air purifier continuously in the main bedroom with doors shut overnight.",
                why="Sustained HEPA filtration steadily lowers indoor PM2.5 concentration while occupants sleep.",
                impact_type="health",
            )
        )
    else:
        indoor_tips.append(
            ActionItem(
                action="Seal window gaps with weatherstripping and designate one clean interior room for rest.",
                why="Reducing uncontrolled outdoor air infiltration lowers indoor PM2.5 exposure without a mechanical purifier.",
                impact_type="health",
            )
        )
    indoor_tips.append(
        ActionItem(
            action="Clean floors with a damp mop instead of dry sweeping and avoid burning incense or coils.",
            why="Wet mopping prevents settled PM10 road dust from resuspending and eliminates indoor smoke emissions.",
            impact_type="both",
        )
    )

    sustainable_alternatives: list[ActionItem] = [
        _commute_sustainable_action(profile.commute_mode),
        ActionItem(
            action="Avoid burning garden waste, dry leaves, or trash and report local open burning to municipal helplines.",
            why="Eliminates toxic open-biomass PM2.5 and black carbon emissions in your immediate neighborhood.",
            impact_type="emission",
        ),
    ]

    return GeminiAdvisoryOutput(
        verdict=verdict,
        morning_actions=morning_actions,
        afternoon_actions=afternoon_actions,
        evening_actions=evening_actions,
        indoor_tips=indoor_tips,
        sustainable_alternatives=sustainable_alternatives,
    )
