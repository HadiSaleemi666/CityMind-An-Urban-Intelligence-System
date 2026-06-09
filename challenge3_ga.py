"""
CHALLENGE 3: AMBULANCE PLACEMENT USING GENETIC ALGORITHM (GA)

EXPLANATION LIKE YOU'RE 5:
===============================================================================
Imagine you have 3 ambulances to park somewhere in the city. You want to park
them so that NO MATTER where someone gets sick, an ambulance is never too far.

The Genetic Algorithm works like EVOLUTION:
  1. Start with 20 random parking plans (population)
  2. Rate each plan: "How much of the city do the ambulances cover?"
  3. Keep the BEST plans (natural selection)
  4. Mix good plans together to make new plans (crossover / reproduction)
  5. Randomly tweak some plans (mutation — like DNA copying errors)
  6. Repeat 50 times (generations)
  7. The best plan that survives is your answer

KEY CONCEPTS:
  Individual     = one parking plan (positions of all 3 ambulances)
  Population     = 20 different parking plans tried at the same time
  Fitness        = how many of the 100 cells are within coverage radius
  Selection      = keep the top 50% of plans (the best ones survive)
  Crossover      = take the first ambulance from Parent 1, rest from Parent 2
  Mutation       = randomly move one ambulance to a new cell (small chance)
  Generation     = one full round of: rate → select → reproduce → mutate

WHY GA FOR THIS PROBLEM:
  - 3 ambulances across a 10×10 grid = C(100, 3) ≈ 161,700 possible placements
  - Brute force would be slow but GA finds a very good answer fast
  - GA explores many regions of the search space simultaneously
  - Better than Hill Climbing because it maintains a diverse population
    and avoids getting stuck in local optima

COVERAGE METRIC:
  A cell (x, y) is "covered" if its Euclidean distance to the nearest ambulance
  is ≤ coverage_radius (default 3 cells).
  We maximise the number of covered cells across the 10×10 = 100 cell grid.
===============================================================================
"""

import random
import math
from typing import List, Tuple, Dict
from challenge1_csp import CityGrid, solve_city_layout
from challenge2_ucs import RoadNetwork, solve_road_network


# Type alias for clarity: an Individual is a list of (x, y) ambulance positions
Individual = List[Tuple[int, int]]


class AmbulanceOptimizer:
    """
    Uses a Genetic Algorithm to find the best ambulance placement.

    LIKE YOU'RE 5:
    It's like breeding racehorses. You start with random horses, race them,
    breed the fastest ones together, and after many generations you end up
    with very fast horses. Here, "fast" means "covers most of the city."
    """

    def __init__(
        self,
        city_grid: CityGrid,
        num_ambulances: int = 3,
        coverage_radius: float = 3.0,
        pop_size: int = 20,
        generations: int = 50,
        mutation_rate: float = 0.1,
    ):
        """
        WHY WE INITIALIZE LIKE THIS:
        - city_grid      : The 10×10 grid (from Challenge 1) so we know which
                           cells exist and where buildings are.
        - num_ambulances : How many ambulances to place (default 3).
        - coverage_radius: A cell is covered if distance ≤ this value (default 3).
                           Using Euclidean (straight-line) distance, same as the
                           provided code.
        - pop_size       : Number of candidate plans in each generation (20).
        - generations    : How many evolution cycles to run (50).
        - mutation_rate  : Probability that one ambulance in a child plan gets
                           randomly relocated (0.1 = 10%).

        LIKE YOU'RE 5:
        Set up the breeding programme: decide how many horses to train,
        how many races to run, and how likely random accidents are.
        """
        self.city = city_grid
        self.num_ambulances = num_ambulances
        self.coverage_radius = coverage_radius
        self.pop_size = pop_size
        self.generations = generations
        self.mutation_rate = mutation_rate

        # Track best fitness across generations for statistics
        self.best_fitness_history: List[int] = []

    # ------------------------------------------------------------------
    # COVERAGE FITNESS
    # ------------------------------------------------------------------

    def _calculate_coverage(self, individual: Individual) -> int:
        """
        WHAT THIS DOES:
        Count how many of the 100 grid cells are within coverage_radius of
        at least one ambulance.  This is the FITNESS function — higher is better.

        LIKE YOU'RE 5:
        Draw a circle of radius 3 around each ambulance.  Count how many
        squares fall inside any of those circles.  More squares = better plan.

        WHY EUCLIDEAN DISTANCE:
        The original code uses sqrt((dx)² + (dy)²).  This measures straight-line
        distance, which models how an ambulance could realistically reach any cell
        on an open grid (even diagonally).  The road network is used for A* routing
        in Challenge 4; here we just want to know spatial coverage.

        WHY NOT HOP DISTANCE:
        Hop distance only counts cardinal steps.  Euclidean is a fairer metric for
        "can this ambulance reach the area quickly?" because it doesn't unfairly
        penalise diagonally placed ambulances.
        """
        covered_cells: set = set()

        for (ax, ay) in individual:
            for x in range(self.city.size):
                for y in range(self.city.size):
                    # Euclidean distance from ambulance to cell
                    dist = math.sqrt((x - ax) ** 2 + (y - ay) ** 2)
                    if dist <= self.coverage_radius:
                        covered_cells.add((x, y))

        return len(covered_cells)

    # ------------------------------------------------------------------
    # INDIVIDUAL CREATION
    # ------------------------------------------------------------------

    def _create_individual(self) -> Individual:
        """
        WHAT THIS DOES:
        Create one random placement plan: pick num_ambulances random (x, y) cells.

        LIKE YOU'RE 5:
        Blindfolded, randomly point at the map 3 times.  That's your starting plan.

        NOTE: Duplicates are allowed in this simple version (two ambulances could
        land on the same cell).  With pop_size=20 and a 100-cell grid this is
        unlikely and doesn't break correctness.
        """
        return [
            (
                random.randint(0, self.city.size - 1),
                random.randint(0, self.city.size - 1),
            )
            for _ in range(self.num_ambulances)
        ]

    # ------------------------------------------------------------------
    # GENETIC OPERATORS
    # ------------------------------------------------------------------

    def _crossover(self, parent1: Individual, parent2: Individual) -> Individual:
        """
        WHAT THIS DOES:
        Combine two parent plans into one child plan.

        HOW IT WORKS:
          - Pick a random split point (1 … num_ambulances-1)
          - Take ambulances [0 … split) from parent1
          - Take ambulances [split … end] from parent2

        LIKE YOU'RE 5:
        You and a friend both have good parking ideas.  You take your first idea
        and your friend's remaining ideas to make a mixed plan.

        WHY THIS HELPS:
        Good sub-solutions from different parents can combine into an even better
        child solution.  This is why GAs outperform random search.
        """
        split = random.randint(1, self.num_ambulances - 1)
        return parent1[:split] + parent2[split:]

    def _mutate(self, individual: Individual) -> Individual:
        """
        WHAT THIS DOES:
        With probability mutation_rate, randomly move ONE ambulance to a new cell.

        LIKE YOU'RE 5:
        Occasionally, one ambulance gets relocated completely at random.
        Most of the time nothing changes — but sometimes the random move
        discovers a better spot we'd never have tried otherwise.

        WHY MUTATION MATTERS:
        Without mutation the GA can get stuck — every generation just mixes the
        same good positions.  Mutation injects new information and lets the search
        escape local optima.
        """
        # Work on a copy so we don't accidentally modify the parent list
        individual = list(individual)

        if random.random() < self.mutation_rate:
            idx = random.randint(0, self.num_ambulances - 1)
            individual[idx] = (
                random.randint(0, self.city.size - 1),
                random.randint(0, self.city.size - 1),
            )

        return individual

    # ------------------------------------------------------------------
    # MAIN EVOLUTION LOOP
    # ------------------------------------------------------------------

    def optimize(self) -> Tuple[Individual, int]:
        """
        WHAT THIS DOES:
        Run the full Genetic Algorithm evolution cycle and return the best
        ambulance placement found along with its coverage count.

        HOW IT WORKS STEP BY STEP:
          1. Create pop_size random individuals (initial population)
          2. For each generation:
             a. Sort population by fitness (coverage), best first
             b. Keep the top 50% (elitism / selection)
             c. Fill the other 50% with children made by crossover + mutation
          3. After all generations, pick the single best individual

        LIKE YOU'RE 5:
        Run 50 rounds of a talent show.
          - Everyone performs (coverage is measured).
          - Bottom half goes home.
          - Top half pairs up and creates new contestants (crossover).
          - Sometimes a new contestant has a random quirk (mutation).
          - After 50 rounds, the winner is your answer.

        RETURNS:
          best_solution : list of (x, y) tuples — where to park the ambulances
          max_coverage  : number of cells covered by that solution (0–100)
        """
        # ---- Step 1: Initialise population ----
        population: List[Individual] = [
            self._create_individual() for _ in range(self.pop_size)
        ]

        for generation in range(self.generations):
            # ---- Step 2a: Sort by fitness (descending — highest coverage first) ----
            population = sorted(
                population, key=self._calculate_coverage, reverse=True
            )

            # Track best fitness for stats
            self.best_fitness_history.append(
                self._calculate_coverage(population[0])
            )

            # ---- Step 2b: Keep top 50% (selection / elitism) ----
            survivors = population[: self.pop_size // 2]
            next_generation: List[Individual] = list(survivors)

            # ---- Step 2c: Fill remaining slots with crossover + mutation ----
            while len(next_generation) < self.pop_size:
                # Pick two parents from survivors at random
                p1 = random.choice(survivors)
                p2 = random.choice(survivors)
                child = self._mutate(self._crossover(p1, p2))
                next_generation.append(child)

            population = next_generation

        # ---- Step 3: Return the best individual from the final population ----
        best_solution = max(population, key=self._calculate_coverage)
        max_coverage = self._calculate_coverage(best_solution)

        return best_solution, max_coverage


# ------------------------------------------------------------------
# MAIN SOLVER FUNCTION  (mirrors solve_city_layout / solve_road_network)
# ------------------------------------------------------------------

def solve_ambulance_placement(
    grid: CityGrid,
) -> Tuple[Individual, int, float, Dict]:
    """
    MAIN FUNCTION: Solve Challenge 3 using the Genetic Algorithm.

    LIKE YOU'RE 5:
    Given the finished city (from Challenge 1), find where to park 3 ambulances
    so they can reach as much of the city as possible.

    WHAT IT RETURNS:
      best_placement : list of 3 (x, y) coordinates
      coverage_count : number of the 100 cells covered
      coverage_pct   : coverage_count expressed as a percentage
      stats          : dictionary of diagnostic information
    """
    optimizer = AmbulanceOptimizer(city_grid=grid)
    best_placement, coverage_count = optimizer.optimize()

    total_cells = grid.size * grid.size           # always 100
    coverage_pct = (coverage_count / total_cells) * 100

    stats = {
        'num_ambulances': optimizer.num_ambulances,
        'coverage_radius': optimizer.coverage_radius,
        'pop_size': optimizer.pop_size,
        'generations': optimizer.generations,
        'mutation_rate': optimizer.mutation_rate,
        'cells_covered': coverage_count,
        'total_cells': total_cells,
        'coverage_pct': coverage_pct,
        'best_fitness_history': optimizer.best_fitness_history,
    }

    return best_placement, coverage_count, coverage_pct, stats


# ------------------------------------------------------------------
# PRINT HELPER  (mirrors print_city_layout / print_road_network)
# ------------------------------------------------------------------

def print_ambulance_placement(
    grid: CityGrid,
    placement: Individual,
    coverage_count: int,
    coverage_pct: float,
) -> None:
    """
    WHAT THIS DOES:
    Print the grid with ambulance positions overlaid so humans can see the result.

    LIKE YOU'RE 5:
    Draw the city map and mark where the ambulances are parked with a big 🚑.
    If a cell is covered by an ambulance, shade it with ·.
    """
    symbols = {
        'hospital':        '🏥',
        'school':          '🏫',
        'industrial':      '⚙️ ',
        'residential':     '🏠',
        'power_plant':     '⚡',
        'ambulance_depot': '🚑',
    }

    # Build a set of covered cells and ambulance cells for fast lookup
    ambulance_set = set(placement)
    covered: set = set()
    radius = 3.0
    for (ax, ay) in placement:
        for x in range(grid.size):
            for y in range(grid.size):
                if math.sqrt((x - ax) ** 2 + (y - ay) ** 2) <= radius:
                    covered.add((x, y))

    print("\nAMBULANCE PLACEMENT (Challenge 3 - Genetic Algorithm Solution):")
    print("=" * 60)
    print(f"Grid size: {grid.size}×{grid.size}")
    print(f"Ambulances placed at: {placement}")
    print(f"Cells covered: {coverage_count}/{grid.size * grid.size} "
          f"({coverage_pct:.1f}%)")
    print()

    # Column headers
    print("     ", end="")
    for x in range(grid.size):
        print(f"{x:2d}", end=" ")
    print()

    for y in range(grid.size):
        print(f"{y:2d} |", end="")
        for x in range(grid.size):
            cell = grid.grid[x][y]
            if (x, y) in ambulance_set:
                print("🚑", end=" ")
            elif cell is not None:
                print(symbols.get(cell, "? "), end=" ")
            elif (x, y) in covered:
                print(" ░", end=" ")   # covered empty cell
            else:
                print(" .", end=" ")   # uncovered empty cell
        print("|")

    print()
    print("Legend: 🚑 = ambulance  ░ = covered cell  . = uncovered cell")
    print()
    print("Ambulance positions:")
    for i, (ax, ay) in enumerate(placement, 1):
        print(f"  Ambulance {i}: ({ax}, {ay})")


# ------------------------------------------------------------------
# STANDALONE ENTRY POINT
# ------------------------------------------------------------------

if __name__ == "__main__":
    # Depend on Challenge 1 output (grid with 6 locations placed)
    success, grid, _ = solve_city_layout()

    print("\n" + "=" * 60)
    print("CHALLENGE 3: AMBULANCE PLACEMENT - GENETIC ALGORITHM")
    print("=" * 60)

    if success:
        placement, coverage_count, coverage_pct, stats = solve_ambulance_placement(grid)

        print_ambulance_placement(grid, placement, coverage_count, coverage_pct)

        print("Statistics:")
        print(f"  Population size   : {stats['pop_size']}")
        print(f"  Generations run   : {stats['generations']}")
        print(f"  Mutation rate     : {stats['mutation_rate']}")
        print(f"  Coverage radius   : {stats['coverage_radius']} cells")
        print(f"  Cells covered     : {stats['cells_covered']} / {stats['total_cells']}")
        print(f"  Coverage          : {stats['coverage_pct']:.1f}%")
    else:
        print("✗ Cannot run Challenge 3: Challenge 1 (CSP) failed.")
