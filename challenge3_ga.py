
import random
import math
from typing import List, Tuple, Dict
from challenge1_csp import CityGrid, solve_city_layout
from challenge2_ucs import RoadNetwork, solve_road_network


# Type alias for clarity: an Individual is a list of (x, y) ambulance positions
Individual = List[Tuple[int, int]]


class AmbulanceOptimizer:
    

    def __init__(
        self,
        city_grid: CityGrid,
        num_ambulances: int = 3,
        coverage_radius: float = 3.0,
        pop_size: int = 20,
        generations: int = 50,
        mutation_rate: float = 0.1,
    ):
    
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
        split = random.randint(1, self.num_ambulances - 1)
        return parent1[:split] + parent2[split:]

    def _mutate(self, individual: Individual) -> Individual:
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
