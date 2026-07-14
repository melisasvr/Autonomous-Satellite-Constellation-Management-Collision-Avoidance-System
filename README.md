# 🛰️ Autonomous Satellite Constellation Management & Collision Avoidance System

**AI-driven mission control that autonomously tracks, predicts, and resolves satellite collision risks across thousands of orbiting assets in real time.**

A live, interactive simulation of a satellite mega-constellation (Starlink/Kuiper-style) that detects conjunction (near-collision) events between satellites and debris, scores collision risk using a probabilistic model, and recommends autonomous avoidance maneuvers — the same class of decision-making a real satellite operations center performs continuously.

---

## 🎯 Why This Project

As mega-constellations scale into the tens of thousands of satellites, human-in-the-loop collision avoidance becomes physically impossible. Operators need autonomous systems that can screen for conjunctions, quantify risk, and recommend fuel-efficient avoidance maneuvers without waiting on a human to approve every decision. This project simulates the entire pipeline end-to-end, from orbital mechanics through decision-making.

---

## ✨ Key Features

- **Realistic constellation simulation** Walker-Delta orbital pattern generation (the same geometry used by Starlink), with configurable orbital planes, satellites per plane, altitude, and inclination.
- **Live orbital propagation** Keplerian two-body mechanics compute true satellite positions at any simulated timestamp.
- **KDTree-accelerated conjunction detection** spatial-index screening avoids expensive O(n²) pairwise distance checks at constellation scale.
- **Probabilistic collision risk scoring** Gaussian encounter-plane model estimates Probability of Collision (Pc), classified into LOW / MEDIUM / HIGH / CRITICAL risk tiers.
- **Autonomous maneuver planner** rule-based decision layer selects which satellite maneuvers (based on fuel margin and maneuver history), computes an avoidance delta-v budget, and estimates fuel cost.
- **Space weather integration** simulated geomagnetic activity (Kp-index, solar flux) dynamically modulates collision-risk uncertainty, mirroring how real atmospheric drag affects orbit predictions.
- **Live play/pause simulation** the mission clock auto-advances, satellite positions animate in real time, and every metric (conjunctions, risk counts, maneuver plans) recalculates live.
- **Interactive 3D mission control dashboard** full 3D Earth-centered visualization with rotatable camera, live conjunction highlighting, and a 4-tab operations view (3D View, Conjunction Analysis, Maneuver Planner, Space Weather).

---

## 🧰 Tech Stack

| Layer | Tools |
|---|---|
| Simulation engine | Python, NumPy |
| Spatial indexing / conjunction screening | SciPy (`cKDTree`) |
| Data handling | Pandas |
| Visualization | Plotly (3D scatter/surface, live charts) |
| Dashboard / UI | Streamlit (`st.fragment` for real-time auto-refresh) |
| Orbital mechanics | Custom Keplerian propagation (semi-major axis, inclination, RAAN, mean motion) |

---

## 🏗️ Architecture

```
┌─────────────────────────┐
│  Constellation Generator │  Walker-Delta pattern → N satellites
└────────────┬─────────────┘
             │
┌────────────▼─────────────┐     ┌──────────────────────┐
│   Orbital Propagation     │◄────│  Space Weather Feed   │
│   (Keplerian mechanics)   │     │  (Kp-index, solar flux)│
└────────────┬─────────────┘     └──────────────────────┘
             │  positions @ time t
┌────────────▼─────────────┐
│  Conjunction Screening    │  KDTree spatial query
│  (proximity detection)    │
└────────────┬─────────────┘
             │  candidate pairs
┌────────────▼─────────────┐
│  Risk Scoring Engine      │  Probability of Collision (Pc)
│  (Gaussian encounter model)│  → LOW/MEDIUM/HIGH/CRITICAL
└────────────┬─────────────┘
             │  high-risk pairs
┌────────────▼─────────────┐
│  Autonomous Maneuver      │  fuel-aware satellite selection
│  Planner (decision layer) │  → delta-v + fuel cost estimate
└────────────┬─────────────┘
             │
┌────────────▼─────────────┐
│  Streamlit Live Dashboard │  3D view · risk tables · maneuver plans
│  (auto-refreshing)        │
└───────────────────────────┘
```

---

## 🔗 How This Connects to the Rest of the Portfolio

This project is the **integration capstone** of a broader space-tech portfolio; it consumes outputs from, and mirrors the logic of, four other projects:

- 🧠 **Satellite Onboard AI** → the maneuver planner mirrors the kind of autonomous decision logic an onboard AI agent would execute without ground control approval.
- 🌤️ **Space Weather Forecasting** → geomagnetic activity data feeds directly into this system's drag and collision-risk uncertainty model.
- 🖼️ **Satellite Image Analysis** → provides ground-truth visual verification for flagged conjunction events.
- ☄️ **Asteroid Detection** → shares its detection/screening pipeline architecture (proximity search → risk scoring → alerting).
- 🗑️ **Orbital Debris Tracking** → debris-field objects are ingested directly as conjunction candidates in this system's screening engine.

---

## 🚀 Getting Started

```bash
pip install -r requirements.txt
streamlit run constellation_management_app.py
```

Then open `http://localhost:8501`, click **▶ Play** in the sidebar, and watch the constellation animate live, including a guaranteed CRITICAL-risk demo conjunction (toggle in the sidebar) so you can immediately see the full detection → risk-scoring → maneuver-recommendation pipeline in action.

---

## 📌 Notes

This is a portfolio/demo simulation, not flight software. Orbital propagation uses simplified two-body Keplerian mechanics (not full SGP4/perturbation models), and the Probability-of-Collision model is a simplified Gaussian approximation rather than a full covariance-based (Foster/Akella) formulation. The architecture and decision pipeline, however, mirror real satellite conjunction-assessment workflows.

## 📄 License

- MIT is  free to use and adapt for your own portfolio or learning purposes.
