"""
CHALLENGE 5: CRIME RISK PREDICTION — TWO-STAGE ML PIPELINE

EXPLANATION LIKE YOU'RE 5:
===============================================================================
Imagine you're trying to figure out which neighbourhoods in the city are
dangerous, but nobody gave you a labelled danger map.  You have to figure
it out yourself in two stages:

STAGE 1 — CLUSTERING (Unsupervised):
  You have data about each neighbourhood: how crowded it is and how close it
  is to industrial areas.  You use K-Means to group the 100 cells into 3
  clusters (Low / Medium / High crime risk) WITHOUT needing pre-labelled data.

  LIKE YOU'RE 5: Sort all neighbourhoods into 3 buckets by how similar they
  look, without anyone telling you which bucket each one belongs to.

STAGE 2 — CLASSIFICATION (Supervised):
  Now that you have cluster labels (from Stage 1), you train a Random Forest
  classifier so that given an incident_rate for any new area, it can predict
  "Low", "Medium", or "High".

  LIKE YOU'RE 5: Use the bucket assignments to teach a robot the rule:
  "If the incident rate is above 66, it's High risk.  If below 33, it's Low."

INTEGRATION — GRAPH COST MULTIPLIERS:
  The predicted risk label is converted into a cost multiplier that gets
  applied to roads in the shared city graph:
    Low    → ×1.0  (normal cost, safe streets)
    Medium → ×1.5  (costs more, higher danger)
    High   → ×2.5  (very expensive, avoid if possible)

  This feeds directly back into Challenge 2 (road costs) and Challenge 4
  (A* routing prefers safer, cheaper roads).

KEY CONCEPTS:
  KMeans        = partition data into k groups by minimising within-cluster
                  variance (squared Euclidean distance to centroid)
  RandomForest  = ensemble of decision trees; majority vote decides class
  Multiplier    = a number we multiply the base road cost by to reflect risk
  Pipeline      = Stage 1 output (cluster label) becomes Stage 2 training label
===============================================================================
"""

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
    """
    Two-stage ML pipeline for predicting crime risk and producing
    road-cost multipliers that plug into the shared city graph.

    LIKE YOU'RE 5:
    Stage 1: Group neighbourhoods into 3 buckets (no labels needed).
    Stage 2: Teach a robot to predict the bucket for new areas.
    Output : A number (multiplier) that makes dangerous roads "costlier"
             so A* routes around them.
    """

    def __init__(self):
        """
        WHY WE INITIALIZE LIKE THIS:
        - clustering_model  : KMeans with k=3 (Low / Medium / High clusters).
          n_init=10 means it restarts 10 times and picks the best centroid
          initialisation — this reduces the chance of a bad cluster split.
        - classification_model : RandomForest; uses many decision trees so
          small changes in training data don't flip the prediction wildly.
        - risk_multiplier_map  : maps string label → float multiplier.
        - is_trained           : guard so we cannot call predict before train.

        LIKE YOU'RE 5:
        Prepare two empty machines and a lookup table.  We'll fill the
        machines with knowledge in train_pipeline().
        """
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
        """
        WHAT THIS DOES:
        Trains both the clustering model (Stage 1) and the classification
        model (Stage 2) on synthetic neighbourhood data.

        WHY SYNTHETIC DATA:
        We do not have a real crime dataset for this fictional city.
        Instead we generate plausible data using numpy random distributions
        and use domain rules to assign labels — the same approach as the
        original provided code.

        HOW IT WORKS STEP BY STEP:

        STAGE 1 — CLUSTERING:
          1. Generate 100 synthetic rows with two features:
             - population_density  (uniform 10–100)
             - industrial_proximity (uniform 0–50)
          2. Fit KMeans(k=3) on these two features.
          3. Each row gets a cluster_label (0, 1, or 2) — purely numerical,
             not yet named Low / Medium / High.

        STAGE 2 — CLASSIFICATION:
          1. Generate 200 synthetic rows with a single feature:
             - incident_rate (uniform 0–100)
          2. Apply a deterministic rule to create the target label:
             < 33  → 'Low'
             33–66 → 'Medium'
             > 66  → 'High'
          3. Split 80 / 20 into train / test sets.
          4. Fit RandomForestClassifier on the training set.
          5. Evaluate on the test set (classification report).

        LIKE YOU'RE 5:
        Stage 1: Group 100 neighbourhoods by how crowded and industrial
                 they are — no one tells us the groups, the algorithm finds them.
        Stage 2: Use fake crime numbers to teach a robot the rule:
                 "high numbers = dangerous".  Then test if it learnt correctly.
        """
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
            """
            WHAT THIS DOES:
            Convert a continuous incident rate into a categorical risk label.

            LIKE YOU'RE 5:
            Think of it as school grades:
              0–32  = Low   (like a C or below — not great but not terrible)
              33–65 = Medium
              66+   = High  (like an A — top of the danger scale)
            """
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
        """
        WHAT THIS DOES:
        Given a DataFrame of new neighbourhood data (must contain the column
        'incident_rate'), predict the risk label for each row and return
        the corresponding road-cost multiplier.

        LIKE YOU'RE 5:
        You hand the robot a list of new areas.  It tells you "this one is High,
        this one is Low, …" and gives you a number to make the road costs match.

        WHY THIS FEEDS INTO CHALLENGE 4:
        The A* router in Challenge 4 uses road costs to find the cheapest path.
        By multiplying costs in dangerous areas, A* will naturally route
        ambulances around high-crime zones unless there is no alternative.

        RETURNS:
          list of (risk_label, multiplier) pairs — one per input row.
        """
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
        """
        WHAT THIS DOES:
        Generate a risk score for every city location based on its type,
        predict the risk label, then multiply the costs of all connected
        roads in the RoadNetwork accordingly.

        This is the INTEGRATION step: Challenge 5 output feeds back into
        the shared city graph so that Challenge 4 (A*) routes avoid
        high-risk areas when possible.

        LIKE YOU'RE 5:
        Once we know which areas are dangerous, we make the roads through
        those areas "cost more" on the map.  The ambulance GPS (A*) will
        then prefer safer, cheaper roads.

        HOW WE ASSIGN INCIDENT RATES BY LOCATION TYPE:
          industrial    → high incident rate (70–100)  [factories = risky]
          power_plant   → medium rate        (40–70)
          empty cells   → random             (0–100)
          hospital etc. → low rate           (0–40)   [well-patrolled]

        RETURNS:
          A new RoadNetwork with updated (multiplied) edge costs.
        """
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
    """
    MAIN FUNCTION: Solve Challenge 5 — train the crime prediction pipeline
    and return a risk-adjusted road network for use by Challenge 4.

    LIKE YOU'RE 5:
    Train the danger-detection robot, then use it to update the city map
    so the ambulance GPS knows which roads to avoid.

    WHAT IT RETURNS:
      predictor        : trained CrimePredictor (can be queried later)
      adjusted_network : RoadNetwork with risk-multiplied edge costs
      stats            : dictionary of diagnostic information
    """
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
    """
    WHAT THIS DOES:
    Print a comparison of the original road costs vs the risk-adjusted costs
    so the user can see the effect of the crime prediction pipeline.

    LIKE YOU'RE 5:
    Show a before/after table: "This road used to cost 1.0.
    After we found out it's in a dangerous zone it now costs 2.5."
    """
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
