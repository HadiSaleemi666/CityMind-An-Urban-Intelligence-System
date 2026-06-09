import random
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from challenge1_csp import CityGrid, solve_city_layout
from challenge2_ucs import RoadNetwork, solve_road_network


# ------------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------------

# Risk labels produced by the pipeline
RISK_LABELS = ['Low', 'Medium', 'High']

# How much each label multiplies a road's base cost
# Low risk  → no penalty  (safe area, ambulances travel freely)
# Medium    → 50 % extra  (moderate danger slows response)
# High      → 150 % extra (dangerous zone; A* will route around it)
RISK_MULTIPLIER_MAP: Dict[str, float] = {
    'Low':    1.0,
    'Medium': 1.5,
    'High':   2.5,
}


# ------------------------------------------------------------------
# CRIME PREDICTOR
# ------------------------------------------------------------------

class CrimePredictor:

    def __init__(self):
        # Stage 1: Unsupervised clustering
        self.clustering_model = KMeans(n_clusters=3, random_state=42, n_init=10)

        # Stage 2: Supervised classification
        self.classification_model = RandomForestClassifier(random_state=42)

        # Integration mapping (label → road-cost multiplier)
        self.risk_multiplier_map: Dict[str, float] = RISK_MULTIPLIER_MAP

        # Has train_pipeline() been called successfully?
        self.is_trained: bool = False

        # Store the classification report string for printing
        self._report: str = ""

    # ------------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------------

    def train_pipeline(self) -> None:
        np.random.seed(42)

        # ---- STAGE 1: Clustering ----
        unsupervised_data = pd.DataFrame({
            'population_density':   np.random.uniform(10, 100, 100),
            'industrial_proximity': np.random.uniform(0, 50, 100),
        })
        # fit_predict assigns each row a cluster id (0, 1, or 2)
        unsupervised_data['cluster_label'] = self.clustering_model.fit_predict(
            unsupervised_data[['population_density', 'industrial_proximity']]
        )

        # ---- STAGE 2: Classification ----
        supervised_data = pd.DataFrame({
            'incident_rate': np.random.uniform(0, 100, 200)
        })

        # Rule-based label assignment (matches the original provided code exactly)
        def assign_risk(rate: float) -> str:
            if rate < 33:
                return 'Low'
            elif rate < 66:
                return 'Medium'
            else:
                return 'High'

        supervised_data['risk_label'] = supervised_data['incident_rate'].apply(
            assign_risk
        )

        # Split and train
        X = supervised_data[['incident_rate']]
        y = supervised_data['risk_label']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.classification_model.fit(X_train, y_train)
        self.is_trained = True

        # Store report for printing later
        y_pred = self.classification_model.predict(X_test)
        self._report = classification_report(y_test, y_pred)

        print("\n[Crime Predictor] Training complete.")
        print("Classification Report:")
        print(self._report)

    # ------------------------------------------------------------------
    # PREDICTION & INTEGRATION
    # ------------------------------------------------------------------

    def predict_graph_costs(
        self, new_neighbourhoods: pd.DataFrame
    ) -> List[Tuple[str, float]]:
        if not self.is_trained:
            raise ValueError(
                "CrimePredictor must be trained before predicting. "
                "Call train_pipeline() first."
            )

        predictions = self.classification_model.predict(new_neighbourhoods)
        multipliers = [self.risk_multiplier_map[label] for label in predictions]

        return list(zip(predictions, multipliers))

    def apply_risk_to_network(
        self, network: RoadNetwork, grid: CityGrid
    ) -> RoadNetwork:
        if not self.is_trained:
            raise ValueError("Call train_pipeline() before apply_risk_to_network().")

        # --- Build a map: location_name → incident_rate ---
        location_incident_rates: Dict[str, float] = {}

        for loc_name in grid.locations:
            if loc_name == 'industrial':
                rate = random.uniform(70, 100)
            elif loc_name == 'power_plant':
                rate = random.uniform(40, 70)
            elif loc_name in ('hospital', 'ambulance_depot'):
                rate = random.uniform(0, 30)   # well-patrolled
            else:
                rate = random.uniform(0, 100)  # school, residential — varies

            location_incident_rates[loc_name] = rate

        # --- Predict risk label for each location ---
        location_risk: Dict[str, str] = {}
        for loc_name, rate in location_incident_rates.items():
            df = pd.DataFrame({'incident_rate': [rate]})
            label, _ = self.predict_graph_costs(df)[0]
            location_risk[loc_name] = label

        # --- Clone the network and apply multipliers ---
        # WHY CLONE: We do not want to permanently alter the original MST.
        #            The caller can decide whether to use the adjusted network.
        adjusted = network.clone()

        # For each edge in the adjusted network, multiply its cost by the
        # MAXIMUM risk multiplier of its two endpoints.
        # WHY MAX: A road connecting a safe hospital to a dangerous industrial
        # zone should reflect the higher danger, not the average.
        new_edges: Dict[Tuple[str, str], float] = {}
        for (loc_a, loc_b), base_cost in adjusted.edges.items():
            mult_a = self.risk_multiplier_map.get(location_risk.get(loc_a, 'Low'), 1.0)
            mult_b = self.risk_multiplier_map.get(location_risk.get(loc_b, 'Low'), 1.0)
            multiplier = max(mult_a, mult_b)
            new_edges[(loc_a, loc_b)] = round(base_cost * multiplier, 4)

        adjusted.edges = new_edges

        # Rebuild adjacency list to match the new edge costs
        for loc in adjusted.adjacency_list:
            adjusted.adjacency_list[loc] = [
                (neighbor, adjusted.edges[(loc, neighbor)])
                for (a, neighbor) in [(loc, n) for n in adjusted.adjacency_list[loc]]
                if (loc, a if a != loc else neighbor) in adjusted.edges
                # rebuild properly below
            ]

        # Cleaner adjacency rebuild
        for loc in adjusted.adjacency_list:
            adjusted.adjacency_list[loc] = []
        for (loc_a, loc_b), cost in adjusted.edges.items():
            adjusted.adjacency_list[loc_a].append((loc_b, cost))

        print("\n[Crime Predictor] Risk applied to road network.")
        print("  Location risk levels:")
        for loc, label in location_risk.items():
            mult = self.risk_multiplier_map[label]
            rate = location_incident_rates[loc]
            print(f"    {loc:20s} | rate={rate:5.1f} | risk={label:6s} | ×{mult}")

        return adjusted


# ------------------------------------------------------------------
# MAIN SOLVER FUNCTION  (mirrors solve_city_layout / solve_road_network)
# ------------------------------------------------------------------

def solve_crime_prediction(
    grid: CityGrid,
    network: RoadNetwork,
) -> Tuple[CrimePredictor, RoadNetwork, Dict]:
    predictor = CrimePredictor()

    # Train both ML stages on synthetic data
    predictor.train_pipeline()

    # Apply risk multipliers to the road network
    adjusted_network = predictor.apply_risk_to_network(network, grid)

    stats = {
        'risk_multiplier_map': predictor.risk_multiplier_map,
        'is_trained': predictor.is_trained,
        'classification_report': predictor._report,
        'original_total_cost': network.get_total_cost(),
        'adjusted_total_cost': adjusted_network.get_total_cost(),
    }

    return predictor, adjusted_network, stats


# ------------------------------------------------------------------
# PRINT HELPER  (mirrors print_road_network)
# ------------------------------------------------------------------

def print_crime_prediction_results(
    predictor: CrimePredictor,
    network: RoadNetwork,
    adjusted_network: RoadNetwork,
    stats: Dict,
) -> None:
    print("\n" + "=" * 70)
    print("CHALLENGE 5: CRIME RISK PREDICTION — ML PIPELINE RESULTS")
    print("=" * 70)

    print("\nRisk Multiplier Map:")
    for label, mult in predictor.risk_multiplier_map.items():
        print(f"  {label:6s} → ×{mult}")

    print(f"\nOriginal network total cost : {stats['original_total_cost']:.2f}")
    print(f"Adjusted network total cost : {stats['adjusted_total_cost']:.2f}")

    print("\nEdge-by-edge comparison (original → adjusted):")
    seen = set()
    for (loc_a, loc_b), orig_cost in network.edges.items():
        edge = tuple(sorted([loc_a, loc_b]))
        if edge in seen:
            continue
        seen.add(edge)
        adj_cost = adjusted_network.edges.get((loc_a, loc_b), orig_cost)
        flag = "  ▲ (risk penalty)" if adj_cost > orig_cost else ""
        print(f"  {loc_a:20s} ↔ {loc_b:20s}  {orig_cost:.2f} → {adj_cost:.4f}{flag}")

    print("\n" + "=" * 70)
    print("Classification Report (Stage 2 — RandomForest):")
    print(stats['classification_report'])


# ------------------------------------------------------------------
# STANDALONE ENTRY POINT
# ------------------------------------------------------------------

if __name__ == "__main__":
    # Depend on Challenge 1 (grid) and Challenge 2 (road network)
    success, grid, _ = solve_city_layout()

    if not success:
        print("✗ Cannot run Challenge 5: Challenge 1 (CSP) failed.")
    else:
        mst, _, _, _ = solve_road_network(grid)

        print("\n" + "=" * 60)
        print("CHALLENGE 5: CRIME RISK PREDICTION")
        print("=" * 60)

        predictor, adjusted_network, stats = solve_crime_prediction(grid, mst)

        print_crime_prediction_results(predictor, mst, adjusted_network, stats)

        # Demo: predict risk for three hypothetical new areas
        print("\nDemo — predicting risk for new neighbourhood data:")
        new_data = pd.DataFrame({'incident_rate': [85.5, 12.1, 45.0]})
        results = predictor.predict_graph_costs(new_data)
        for i, (risk, multiplier) in enumerate(results, 1):
            print(f"  Area {i}: incident_rate={new_data['incident_rate'][i-1]:.1f}"
                  f"  →  Risk: {risk:6s}  |  Cost multiplier: ×{multiplier}")
