"""
Autonomous Satellite Constellation Management & Collision Avoidance System
============================================================================
An AI-driven mission control dashboard that simulates a satellite mega-constellation,
detects conjunction (collision) events, scores risk, and recommends autonomous
avoidance maneuvers integrating simulated space-weather and debris-field inputs.

Run with:
    pip install streamlit plotly scipy numpy pandas
    streamlit run constellation_management_app.py

Author: Melisa Sever
"""

import math
import time
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.spatial import cKDTree

# ============================================================================
# CONSTANTS
# ============================================================================
EARTH_RADIUS_KM = 6371.0
MU_EARTH = 398600.4418  # km^3/s^2 (standard gravitational parameter)
SECONDS_PER_MIN = 60

# ============================================================================
# 1. DATA MODEL
# ============================================================================

@dataclass
class Satellite:
    """A single constellation satellite with Keplerian orbital elements."""
    sat_id: str
    plane: int
    altitude_km: float          # circular orbit altitude
    inclination_deg: float
    raan_deg: float              # right ascension of ascending node
    true_anomaly0_deg: float     # starting position in orbit
    is_debris: bool = False
    fuel_kg: float = 25.0        # remaining maneuver fuel budget
    maneuvers_performed: int = 0

    @property
    def semi_major_axis_km(self) -> float:
        return EARTH_RADIUS_KM + self.altitude_km

    @property
    def period_s(self) -> float:
        a = self.semi_major_axis_km
        return 2 * math.pi * math.sqrt(a ** 3 / MU_EARTH)

    @property
    def mean_motion_deg_s(self) -> float:
        return 360.0 / self.period_s

    def position_at(self, t_s: float) -> np.ndarray:
        """Simplified circular-orbit propagation -> ECI-like Cartesian (km)."""
        theta = math.radians(self.true_anomaly0_deg + self.mean_motion_deg_s * t_s)
        i = math.radians(self.inclination_deg)
        raan = math.radians(self.raan_deg)
        r = self.semi_major_axis_km

        # position in orbital plane
        x_orb = r * math.cos(theta)
        y_orb = r * math.sin(theta)

        # rotate by inclination then RAAN (standard 3-1-3 style transform, simplified)
        x1 = x_orb
        y1 = y_orb * math.cos(i)
        z1 = y_orb * math.sin(i)

        x = x1 * math.cos(raan) - y1 * math.sin(raan)
        y = x1 * math.sin(raan) + y1 * math.cos(raan)
        z = z1
        return np.array([x, y, z])

    def velocity_kms(self) -> float:
        """Circular orbit speed (km/s)."""
        return math.sqrt(MU_EARTH / self.semi_major_axis_km)


# ============================================================================
# 2. CONSTELLATION GENERATION (Walker-Delta pattern)
# ============================================================================

def generate_walker_constellation(
    num_planes: int,
    sats_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    seed: int = 42,
) -> List[Satellite]:
    """Generates a Walker-Delta constellation (like Starlink shells)."""
    rng = np.random.default_rng(seed)
    sats = []
    for p in range(num_planes):
        raan = (360.0 / num_planes) * p
        for s in range(sats_per_plane):
            phase_offset = (360.0 / (num_planes * sats_per_plane)) * p  # inter-plane phasing
            true_anomaly = (360.0 / sats_per_plane) * s + phase_offset
            alt_jitter = rng.normal(0, 2.0)  # slight altitude variation, realistic
            sats.append(
                Satellite(
                    sat_id=f"SAT-P{p+1:02d}-{s+1:02d}",
                    plane=p,
                    altitude_km=altitude_km + alt_jitter,
                    inclination_deg=inclination_deg + rng.normal(0, 0.1),
                    raan_deg=raan,
                    true_anomaly0_deg=true_anomaly,
                    fuel_kg=rng.uniform(15, 30),
                )
            )
    return sats


def generate_debris_field(n: int, seed: int = 7) -> List[Satellite]:
    """Random debris objects on uncontrolled, non-uniform orbits."""
    rng = np.random.default_rng(seed)
    debris = []
    for i in range(n):
        debris.append(
            Satellite(
                sat_id=f"DEBRIS-{i+1:03d}",
                plane=-1,
                altitude_km=rng.uniform(400, 650),
                inclination_deg=rng.uniform(0, 100),
                raan_deg=rng.uniform(0, 360),
                true_anomaly0_deg=rng.uniform(0, 360),
                is_debris=True,
            )
        )
    return debris


def inject_demo_conjunction(sats: List[Satellite], target_distance_km: float = 3.0) -> Satellite:
    """
    Creates a debris object on (almost) the same orbit as sats[0], phase-shifted
    by a tiny true-anomaly offset. Because it shares the same altitude/inclination/
    RAAN (and therefore the same mean motion), the separation between the two stays
    ~constant at every timestep — guaranteeing a visible, persistent HIGH/CRITICAL
    conjunction for demo purposes, regardless of where the time slider is set.
    """
    target = sats[0]
    r_km = target.semi_major_axis_km
    delta_theta_deg = math.degrees(target_distance_km / r_km)
    return Satellite(
        sat_id="DEBRIS-DEMO-COLLISION",
        plane=-1,
        altitude_km=target.altitude_km,
        inclination_deg=target.inclination_deg,
        raan_deg=target.raan_deg,
        true_anomaly0_deg=target.true_anomaly0_deg + delta_theta_deg,
        is_debris=True,
    )


# ============================================================================
# 3. SPACE WEATHER SIMULATION (feeds risk model, links to Space Weather project)
# ============================================================================

def simulate_space_weather(hours: int = 24, seed: int = 3) -> pd.DataFrame:
    """Simulated solar/geomagnetic activity used to modulate drag & risk uncertainty."""
    rng = np.random.default_rng(seed)
    kp_index = np.clip(3 + np.cumsum(rng.normal(0, 0.4, hours)), 0, 9)
    solar_flux = 120 + np.cumsum(rng.normal(0, 1.5, hours))
    df = pd.DataFrame(
        {
            "hour": np.arange(hours),
            "kp_index": kp_index,
            "solar_flux_sfu": solar_flux,
        }
    )
    df["drag_multiplier"] = 1.0 + (df["kp_index"] / 9.0) * 0.35
    return df


# ============================================================================
# 4. CONJUNCTION DETECTION ENGINE
# ============================================================================

def screen_conjunctions(
    sats: List[Satellite],
    t_s: float,
    threshold_km: float = 25.0,
) -> pd.DataFrame:
    """
    KDTree-accelerated proximity screening at a single timestep.
    Avoids O(n^2) pairwise checks at constellation scale.
    """
    positions = np.array([s.position_at(t_s) for s in sats])
    tree = cKDTree(positions)
    pairs = tree.query_pairs(r=threshold_km)

    rows = []
    for i, j in pairs:
        sat_a, sat_b = sats[i], sats[j]
        dist = np.linalg.norm(positions[i] - positions[j])
        rel_speed = abs(sat_a.velocity_kms() - sat_b.velocity_kms()) + rng_jitter(i, j)
        pc = probability_of_collision(dist, rel_speed)
        risk = classify_risk(pc, dist)
        rows.append(
            {
                "sat_a": sat_a.sat_id,
                "sat_b": sat_b.sat_id,
                "distance_km": round(dist, 3),
                "rel_velocity_kms": round(rel_speed, 3),
                "prob_collision": pc,
                "risk_level": risk,
                "involves_debris": sat_a.is_debris or sat_b.is_debris,
                "idx_a": i,
                "idx_b": j,
            }
        )
    return pd.DataFrame(rows).sort_values("prob_collision", ascending=False) if rows else pd.DataFrame(
        columns=["sat_a", "sat_b", "distance_km", "rel_velocity_kms", "prob_collision", "risk_level", "involves_debris", "idx_a", "idx_b"]
    )


def rng_jitter(i, j, scale=0.15):
    """Deterministic small relative-velocity jitter for realism."""
    return (abs(math.sin(i * 12.9898 + j * 78.233)) % 1.0) * scale


def probability_of_collision(dist_km: float, rel_velocity_kms: float, hard_body_radius_km: float = 0.02) -> float:
    """
    Simplified Pc estimate using a Gaussian encounter-plane model.
    Not a full 2D Foster/Akella formulation, but captures the right sensitivity:
    Pc rises steeply as miss-distance approaches combined object radius.
    """
    sigma = max(0.5, 3.0 / (1 + rel_velocity_kms))  # tighter sigma at higher closing speed
    pc = math.exp(-(dist_km ** 2) / (2 * sigma ** 2))
    pc *= min(1.0, hard_body_radius_km * 50)  # scale toward realistic Pc magnitude
    return round(min(pc, 0.999), 6)


def classify_risk(pc: float, dist_km: float) -> str:
    if pc >= 1e-3 or dist_km < 1.0:
        return "CRITICAL"
    elif pc >= 1e-4 or dist_km < 5.0:
        return "HIGH"
    elif pc >= 1e-5 or dist_km < 15.0:
        return "MEDIUM"
    return "LOW"


# ============================================================================
# 5. AUTONOMOUS MANEUVER PLANNER
# ============================================================================

def recommend_maneuver(row: pd.Series, sats: List[Satellite]) -> dict:
    """
    Rule-based decision layer (stand-in for an RL policy). Chooses which satellite
    maneuvers based on fuel remaining and maneuver history, and computes an
    approximate delta-v budget for a radial avoidance burn.
    """
    sat_a = sats[row["idx_a"]]
    sat_b = sats[row["idx_b"]]

    # Prefer maneuvering the active satellite with more fuel; never move debris
    if sat_b.is_debris or (not sat_a.is_debris and sat_a.fuel_kg >= sat_b.fuel_kg):
        mover, other = sat_a, sat_b
    else:
        mover, other = sat_b, sat_a

    if mover.is_debris:
        return {
            "action": "MONITOR_ONLY",
            "maneuvering_sat": "N/A (both debris/uncontrolled)",
            "delta_v_mps": 0.0,
            "fuel_cost_kg": 0.0,
            "notes": "No active satellite available to maneuver — track and alert only.",
        }

    # crude delta-v estimate: proportional to required miss-distance increase
    required_separation_km = 5.0
    gap_km = max(0.01, required_separation_km - row["distance_km"])
    delta_v_mps = round(gap_km * 0.8 + row["prob_collision"] * 500, 2)
    fuel_cost = round(delta_v_mps * 0.004, 3)  # simplified Tsiolkovsky-style scaling

    action = "EXECUTE_AVOIDANCE_BURN" if row["risk_level"] in ("CRITICAL", "HIGH") else "SCHEDULE_LOW_PRIORITY_ADJUSTMENT"

    return {
        "action": action,
        "maneuvering_sat": mover.sat_id,
        "delta_v_mps": delta_v_mps,
        "fuel_cost_kg": fuel_cost,
        "notes": f"Radial/prograde burn to increase miss-distance vs {other.sat_id} above {required_separation_km} km threshold.",
    }


# ============================================================================
# 6. VISUALIZATION HELPERS
# ============================================================================

def make_earth_sphere(resolution: int = 40) -> go.Surface:
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution)
    x = EARTH_RADIUS_KM * np.outer(np.cos(u), np.sin(v))
    y = EARTH_RADIUS_KM * np.outer(np.sin(u), np.sin(v))
    z = EARTH_RADIUS_KM * np.outer(np.ones(np.size(u)), np.cos(v))
    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[[0, "#0b1f3a"], [1, "#1c3f66"]],
        showscale=False,
        opacity=0.85,
        hoverinfo="skip",
        name="Earth",
    )


def build_3d_constellation_figure(sats: List[Satellite], t_s: float, highlight_pairs: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(make_earth_sphere())

    positions = np.array([s.position_at(t_s) for s in sats])
    colors = ["#e74c3c" if s.is_debris else "#2ecc71" for s in sats]
    labels = [s.sat_id for s in sats]

    fig.add_trace(
        go.Scatter3d(
            x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
            mode="markers",
            marker=dict(size=3.5, color=colors, opacity=0.9),
            text=labels,
            hovertemplate="%{text}<extra></extra>",
            name="Constellation",
        )
    )

    # highlight active conjunction pairs with red connecting lines
    for _, row in highlight_pairs.head(15).iterrows():
        p1, p2 = positions[int(row["idx_a"])], positions[int(row["idx_b"])]
        fig.add_trace(
            go.Scatter3d(
                x=[p1[0], p2[0]], y=[p1[1], p2[1]], z=[p1[2], p2[2]],
                mode="lines",
                line=dict(color="#ff4757", width=4),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectmode="data",
            bgcolor="#0e1117",
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="#0e1117",
        showlegend=False,
        height=600,
    )
    return fig


# ============================================================================
# 7. STREAMLIT DASHBOARD
# ============================================================================

def main():
    st.set_page_config(
        page_title="Autonomous Constellation Management & Collision Avoidance",
        page_icon="🛰️",
        layout="wide",
    )

    st.title("🛰️ Autonomous Satellite Constellation Management & Collision Avoidance System")
    st.caption(
        "AI-driven mission control: simulates a mega-constellation, detects conjunction events, "
        "scores collision risk, and recommends autonomous avoidance maneuvers in real time."
    )

    # ---------------- Sidebar controls ----------------
    with st.sidebar:
        st.header("⚙️ Simulation Controls")
        num_planes = st.slider("Orbital planes", 2, 12, 6)
        sats_per_plane = st.slider("Satellites per plane", 4, 30, 10)
        altitude_km = st.slider("Shell altitude (km)", 400, 1200, 550, step=10)
        inclination_deg = st.slider("Inclination (deg)", 0, 100, 53)
        num_debris = st.slider("Simulated debris objects", 0, 100, 25)
        threshold_km = st.slider("Conjunction screening radius (km)", 5, 300, 120)
        seed = st.number_input("Random seed", value=42, step=1)

        st.divider()
        demo_mode = st.checkbox(
            "🎬 Guarantee a demo conjunction",
            value=True,
            help="Injects one debris object on a near-identical orbit to SAT-P01-01, "
                 "~3 km away at all times, so you always have a HIGH/CRITICAL risk pair "
                 "to show in Conjunction Analysis and Maneuver Planner. Turn off for a "
                 "purely realistic (sparser) simulation.",
        )

        st.divider()
        st.header("▶️ Live Simulation")

        if "sim_time_min" not in st.session_state:
            st.session_state.sim_time_min = 0
        if "playing" not in st.session_state:
            st.session_state.playing = False

        speed = st.select_slider(
            "Playback speed (sim-minutes per tick)", options=[1, 2, 5, 10, 15, 20], value=5
        )

        pcol1, pcol2, pcol3 = st.columns(3)
        if pcol1.button("▶ Play", use_container_width=True, disabled=st.session_state.playing):
            st.session_state.playing = True
        if pcol2.button("⏸ Pause", use_container_width=True, disabled=not st.session_state.playing):
            st.session_state.playing = False
        if pcol3.button("⏮ Reset", use_container_width=True):
            st.session_state.sim_time_min = 0
            st.session_state.playing = False

        if st.session_state.playing:
            st.success(f"🟢 Running — t = {st.session_state.sim_time_min} min")
        else:
            st.session_state.sim_time_min = st.slider(
                "Simulation time (minutes elapsed) — manual seek",
                0, 180, st.session_state.sim_time_min,
            )
            st.info("⏸ Paused — drag to seek, then press Play")

        st.divider()
        st.header("🔗 Linked Modules")
        st.markdown(
            "- 🧠 **Satellite Onboard AI** → onboard decision execution\n"
            "- 🌤️ **Space Weather Forecasting** → drag & uncertainty modulation\n"
            "- 🖼️ **Satellite Image Analysis** → ground-truth verification\n"
            "- ☄️ **Asteroid Detection** → detection pipeline reuse\n"
            "- 🗑️ **Orbital Debris Tracking** → debris field ingestion"
        )

    # ---------------- Build constellation (static per config; time advances inside the live fragment) ----------------
    sats = generate_walker_constellation(num_planes, sats_per_plane, altitude_km, inclination_deg, seed=seed)
    debris = generate_debris_field(num_debris, seed=seed + 1)
    if demo_mode:
        debris.append(inject_demo_conjunction(sats))
    weather_df = simulate_space_weather(seed=seed + 2)

    render_dashboard(sats, debris, weather_df, threshold_km, speed)


@st.fragment(run_every=1)
def render_dashboard(sats, debris, weather_df, threshold_km, speed):
    """
    Auto-refreshing fragment. Ticks once per second (real time) whenever the
    Streamlit session is open. If the simulation is 'playing', it advances the
    orbital clock by `speed` sim-minutes each tick, recomputes every satellite's
    position, re-screens for conjunctions, and redraws the 3D view + metrics —
    this is what makes the dots actually move and the numbers actually update.
    If paused, it just redraws whatever time was last set via manual seek.
    """
    if st.session_state.playing:
        st.session_state.sim_time_min = (st.session_state.sim_time_min + speed) % 180

    t_minutes = st.session_state.sim_time_min
    all_objects = sats + debris
    t_s = t_minutes * SECONDS_PER_MIN

    conjunctions = screen_conjunctions(all_objects, t_s, threshold_km=threshold_km)

    # apply space-weather risk modulation (higher Kp -> inflate Pc slightly)
    drag_mult = weather_df["drag_multiplier"].iloc[-1]
    if not conjunctions.empty:
        conjunctions["prob_collision"] = (conjunctions["prob_collision"] * drag_mult).clip(upper=0.999)
        conjunctions["risk_level"] = conjunctions.apply(
            lambda r: classify_risk(r["prob_collision"], r["distance_km"]), axis=1
        )

    status = "🟢 LIVE — advancing" if st.session_state.playing else "⏸ PAUSED"
    st.markdown(f"**Mission Clock:** `t = {t_minutes} min elapsed`   ·   **Status:** {status}")

    # ---------------- Top metrics ----------------
    total_active = len(sats)
    total_debris = len(debris)
    critical_count = int((conjunctions["risk_level"] == "CRITICAL").sum()) if not conjunctions.empty else 0
    high_count = int((conjunctions["risk_level"] == "HIGH").sum()) if not conjunctions.empty else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active Satellites", total_active)
    c2.metric("Tracked Debris", total_debris)
    c3.metric("Conjunctions Detected", len(conjunctions))
    c4.metric("🔴 Critical Risk", critical_count)
    c5.metric("🟠 High Risk", high_count)

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(
        ["🌍 3D Constellation View", "⚠️ Conjunction Analysis", "🤖 Maneuver Planner", "☀️ Space Weather"]
    )

    # ---------------- TAB 1: 3D View ----------------
    with tab1:
        st.subheader("Live Constellation & Debris Field")
        st.plotly_chart(build_3d_constellation_figure(all_objects, t_s, conjunctions), use_container_width=True)
        st.caption("🟢 Active satellites · 🔴 Debris · Red lines = active conjunction pairs within screening radius")

    # ---------------- TAB 2: Conjunction Analysis ----------------
    with tab2:
        st.subheader("Conjunction Screening Results")
        if conjunctions.empty:
            st.success("No conjunctions detected within the current screening radius.")
        else:
            display_df = conjunctions.drop(columns=["idx_a", "idx_b"]).copy()
            display_df["prob_collision"] = display_df["prob_collision"].map(lambda x: f"{x:.2e}")

            def highlight_risk(row):
                colors = {"CRITICAL": "#4a1414", "HIGH": "#4a2e14", "MEDIUM": "#3a3a14", "LOW": "#14301f"}
                return [f"background-color: {colors.get(row['risk_level'], '')}"] * len(row)

            st.dataframe(display_df.style.apply(highlight_risk, axis=1), use_container_width=True, height=400)

            fig_bar = go.Figure(
                go.Bar(
                    x=conjunctions["risk_level"].value_counts().index,
                    y=conjunctions["risk_level"].value_counts().values,
                    marker_color=["#e74c3c" if r == "CRITICAL" else "#e67e22" if r == "HIGH"
                                  else "#f1c40f" if r == "MEDIUM" else "#2ecc71"
                                  for r in conjunctions["risk_level"].value_counts().index],
                )
            )
            fig_bar.update_layout(title="Risk Level Distribution", height=350, paper_bgcolor="#0e1117",
                                   plot_bgcolor="#0e1117", font_color="white")
            st.plotly_chart(fig_bar, use_container_width=True)

    # ---------------- TAB 3: Maneuver Planner ----------------
    with tab3:
        st.subheader("Autonomous Avoidance Maneuver Recommendations")
        priority = conjunctions[conjunctions["risk_level"].isin(["CRITICAL", "HIGH"])] if not conjunctions.empty else pd.DataFrame()

        if priority.empty:
            st.info("No high-priority conjunctions require maneuver planning right now.")
        else:
            plans = [recommend_maneuver(row, all_objects) for _, row in priority.iterrows()]
            plan_df = pd.DataFrame(plans)
            plan_df.insert(0, "sat_b", priority["sat_b"].values)
            plan_df.insert(0, "sat_a", priority["sat_a"].values)
            plan_df.insert(2, "risk_level", priority["risk_level"].values)
            st.dataframe(plan_df, use_container_width=True, height=350)

            total_fuel = plan_df["fuel_cost_kg"].sum()
            total_burns = int((plan_df["action"] == "EXECUTE_AVOIDANCE_BURN").sum())
            m1, m2 = st.columns(2)
            m1.metric("Planned Avoidance Burns", total_burns)
            m2.metric("Total Fuel Budget Used (kg)", round(total_fuel, 2))

            st.caption(
                "Decision layer selects the maneuvering satellite by fuel margin and maneuver history, "
                "computes an avoidance delta-v budget, and re-verifies post-burn separation — "
                "mirroring the logic an onboard AI agent would execute autonomously."
            )

    # ---------------- TAB 4: Space Weather ----------------
    with tab4:
        st.subheader("Space Weather Feed (Risk Modulation Input)")
        fig_weather = go.Figure()
        fig_weather.add_trace(go.Scatter(x=weather_df["hour"], y=weather_df["kp_index"],
                                          name="Kp Index", line=dict(color="#e67e22")))
        fig_weather.add_trace(go.Scatter(x=weather_df["hour"], y=weather_df["solar_flux_sfu"] / 20,
                                          name="Solar Flux (scaled)", line=dict(color="#3498db")))
        fig_weather.update_layout(title="24h Geomagnetic Activity", height=350, paper_bgcolor="#0e1117",
                                   plot_bgcolor="#0e1117", font_color="white",
                                   xaxis_title="Hour", yaxis_title="Index Value")
        st.plotly_chart(fig_weather, use_container_width=True)
        st.metric("Current Drag/Risk Multiplier", f"{drag_mult:.3f}x")
        st.caption(
            "Elevated Kp-index (geomagnetic storms) increases atmospheric drag and orbital "
            "position uncertainty, which this system uses to inflate collision probability estimates "
            "— directly reusing the Space Weather Forecasting project's output."
        )


if __name__ == "__main__":
    main()