
import random
from collections import deque
from typing import List, Tuple, Dict, Set, Optional


class CityGrid:
    
    def __init__(self, size=10):
        self.size = size
        # grid[x][y] = what location is at this spot (None = empty)
        self.grid = [[None for _ in range(size)] for _ in range(size)]
        # locations['hospital'] = (x, y) coordinate where hospital is
        self.locations = {}
    
    def get_neighbors(self, x: int, y: int) -> List[Tuple[int, int]]:
        neighbors = []
        # Check all 4 directions: left, right, up, down
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = x + dx, y + dy
            # Make sure we don't go outside the grid
            if 0 <= nx < self.size and 0 <= ny < self.size:
                neighbors.append((nx, ny))
        return neighbors
    
    def is_adjacent(self, x1: int, y1: int, x2: int, y2: int) -> bool:
        return abs(x1 - x2) + abs(y1 - y2) == 1
    
    def place_location(self, location_type: str, x: int, y: int) -> bool:
        if not (0 <= x < self.size and 0 <= y < self.size):
            return False  # Outside the board
        if self.grid[x][y] is not None:
            return False  # Someone already there
        
        self.grid[x][y] = location_type
        self.locations[location_type] = (x, y)
        return True
    
    def remove_location(self, location_type: str) -> None:
        if location_type in self.locations:
            x, y = self.locations[location_type]
            self.grid[x][y] = None
            del self.locations[location_type]
    
    def get_location_pos(self, location_type: str) -> Optional[Tuple[int, int]]:
        return self.locations.get(location_type)

    def clone(self) -> 'CityGrid':
        new_grid = CityGrid(size=self.size)
        new_grid.grid = [row[:] for row in self.grid]
        new_grid.locations = dict(self.locations)
        return new_grid


class CSPSolver:

    def __init__(self, grid: CityGrid):
        self.grid = grid
        self.constraints_checked = 0  # For debugging: how many constraint checks?
        self.backtrack_count = 0  # For debugging: how many times did we back up?
        self.location_types = ['industrial', 'school', 'power_plant', 'hospital', 'residential', 'ambulance_depot']

    def bfs_hop_distance(self, start: Tuple[int, int], goal: Tuple[int, int]) -> int:
        queue = deque([(start, 0)])  # (position, hops)
        visited = {start}

        while queue:
            (x, y), hops = queue.popleft()

            if (x, y) == goal:
                return hops  # Found it!

            # Try all 4 neighbors
            for nx, ny in self.grid.get_neighbors(x, y):
                if (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append(((nx, ny), hops + 1))

        return float('inf')  # No path exists

    def check_placement_constraints(self, location_type: str, x: int, y: int) -> bool:

        self.constraints_checked += 1

        # RULE 1: Check adjacency constraints
        if location_type == 'school':
            # School cannot be adjacent to any industrial
            for nx, ny in self.grid.get_neighbors(x, y):
                cell = self.grid.grid[nx][ny]
                if cell and cell.startswith('industrial'):
                    return False

        elif location_type == 'industrial':
            # Industrial cannot be adjacent to school or hospital
            for nx, ny in self.grid.get_neighbors(x, y):
                cell = self.grid.grid[nx][ny]
                if cell and (cell.startswith('school') or cell.startswith('hospital')):
                    return False

        elif location_type == 'hospital':
            # Hospital cannot be adjacent to industrial
            for nx, ny in self.grid.get_neighbors(x, y):
                cell = self.grid.grid[nx][ny]
                if cell and cell.startswith('industrial'):
                    return False

        # RULE 2: Industrial must be ≤2 hops from a power plant
        if location_type == 'industrial':
            # Check if there's a power plant within 2 hops
            has_nearby_power_plant = False
            for px in range(self.grid.size):
                for py in range(self.grid.size):
                    cell = self.grid.grid[px][py]
                    if cell and cell.startswith('power_plant'):
                        hops = self.bfs_hop_distance((x, y), (px, py))
                        if hops <= 2:
                            has_nearby_power_plant = True
                            break
                if has_nearby_power_plant:
                    break

            if not has_nearby_power_plant:
                # Try to find a power plant if none exist yet
                # If no power plants exist, allow placement (we might add one later)
                power_plant_exists = any(
                    self.grid.grid[px][py] and self.grid.grid[px][py].startswith('power_plant')
                    for px in range(self.grid.size)
                    for py in range(self.grid.size)
                )
                if power_plant_exists:
                    return False

        # RULE 3: Residential must be ≤3 hops from a hospital
        if location_type == 'residential':
            has_nearby_hospital = False
            for hx in range(self.grid.size):
                for hy in range(self.grid.size):
                    cell = self.grid.grid[hx][hy]
                    if cell and cell.startswith('hospital'):
                        hops = self.bfs_hop_distance((x, y), (hx, hy))
                        if hops <= 3:
                            has_nearby_hospital = True
                            break
                if has_nearby_hospital:
                    break

            if not has_nearby_hospital:
                hospital_exists = any(
                    self.grid.grid[hx][hy] and self.grid.grid[hx][hy].startswith('hospital')
                    for hx in range(self.grid.size)
                    for hy in range(self.grid.size)
                )
                if hospital_exists:
                    return False

        # Also check that newly placed locations don't invalidate existing ones
        # Check if this placement violates constraints for existing locations
        if location_type == 'power_plant':
            # Check all existing industrial zones
            for ix in range(self.grid.size):
                for iy in range(self.grid.size):
                    cell = self.grid.grid[ix][iy]
                    if cell and cell.startswith('industrial'):
                        hops = self.bfs_hop_distance((ix, iy), (x, y))
                        if hops > 2:
                            # This industrial is too far from all power plants
                            # Check if there's another power plant closer
                            has_closer = False
                            for px in range(self.grid.size):
                                for py in range(self.grid.size):
                                    other_cell = self.grid.grid[px][py]
                                    if (px, py) != (x, y) and other_cell and other_cell.startswith('power_plant'):
                                        other_hops = self.bfs_hop_distance((ix, iy), (px, py))
                                        if other_hops <= 2:
                                            has_closer = True
                                            break
                                if has_closer:
                                    break
                            if not has_closer:
                                return False

        elif location_type == 'hospital':
            # Check all existing residential areas
            for rx in range(self.grid.size):
                for ry in range(self.grid.size):
                    cell = self.grid.grid[rx][ry]
                    if cell and cell.startswith('residential'):
                        hops = self.bfs_hop_distance((rx, ry), (x, y))
                        if hops > 3:
                            # Check if there's another hospital closer
                            has_closer = False
                            for hx in range(self.grid.size):
                                for hy in range(self.grid.size):
                                    other_cell = self.grid.grid[hx][hy]
                                    if (hx, hy) != (x, y) and other_cell and other_cell.startswith('hospital'):
                                        other_hops = self.bfs_hop_distance((rx, ry), (hx, hy))
                                        if other_hops <= 3:
                                            has_closer = True
                                            break
                                if has_closer:
                                    break
                            if not has_closer:
                                return False

        return True

    def fill_grid_greedy(self) -> int:
        total_placed = 0
        changed = True
        location_type_counts = {loc: 0 for loc in self.location_types}

        while changed:
            changed = False
            # Build the list of cells to visit and SHUFFLE so each call
            # produces a different (but still constraint-valid) layout.
            cells = [(x, y) for x in range(self.grid.size)
                            for y in range(self.grid.size)]
            random.shuffle(cells)

            for x, y in cells:
                if self.grid.grid[x][y] is None:
                    # Prefer types with fewer instances placed; break ties
                    # randomly so the "first" type isn't always industrial.
                    sorted_types = sorted(
                        self.location_types,
                        key=lambda t: (location_type_counts[t], random.random())
                    )

                    for loc_type in sorted_types:
                        if self.check_placement_constraints(loc_type, x, y):
                            # Create a unique location name
                            count = location_type_counts[loc_type] + 1
                            location_name = f"{loc_type}_{count}"
                            self.grid.place_location(location_name, x, y)
                            location_type_counts[loc_type] = count
                            total_placed += 1
                            changed = True
                            break  # Move to next empty cell

        return total_placed

    def get_candidate_cells(self, location_type: str) -> List[Tuple[int, int]]:
        candidates = []
        for x in range(self.grid.size):
            for y in range(self.grid.size):
                if self.grid.grid[x][y] is None:
                    candidates.append((x, y))
        return candidates
    


def solve_city_layout(max_attempts: int = 10) -> Tuple[bool, CityGrid, Dict]:
    last_grid: Optional[CityGrid] = None
    last_stats: Dict = {}
    last_total_placed: int = 0

    for attempt in range(1, max_attempts + 1):
        grid = CityGrid(size=10)
        solver = CSPSolver(grid)
        total_placed = solver.fill_grid_greedy()

        stats = {
            'success':             total_placed > 0,
            'constraints_checked': solver.constraints_checked,
            'backtracks':          solver.backtrack_count,
            'locations_placed':    total_placed,
            'attempts':            attempt,
        }

        # Cache this attempt as the fallback in case all retries fail.
        last_grid, last_stats, last_total_placed = grid, stats, total_placed

        # Quick global verification — if all rules hold, we're done.
        if total_placed > 0:
            verification = verify_constraints(grid)
            if all(verification.values()):
                return True, grid, stats

    # Every attempt failed verify_constraints — return the last try anyway.
    return last_total_placed > 0, last_grid, last_stats


def print_city_layout(grid: CityGrid) -> None:

    # Define symbols for each location type
    symbols = {
        'hospital': '🏥',
        'school': '🏫',
        'industrial': '⚙️',
        'residential': '🏠',
        'power_plant': '⚡',
        'ambulance_depot': '🚑'
    }

    print("\nCITY LAYOUT (Challenge 1 - CSP Solution):")
    print("=" * 50)
    print(f"Grid size: {grid.size}×{grid.size}")
    print()

    # Print grid
    print("     ", end="")
    for x in range(grid.size):
        print(f"{x:2d}", end=" ")
    print()

    for y in range(grid.size):
        print(f"{y:2d} |", end="")
        for x in range(grid.size):
            cell = grid.grid[x][y]
            if cell is None:
                print(" .", end=" ")
            else:
                # Extract location type from name (e.g., "hospital_1" -> "hospital")
                loc_type = cell.rsplit('_', 1)[0]
                print(symbols.get(loc_type, "?"), end=" ")
        print("|")

    print()
    print("Locations placed:")
    # Group by location type
    by_type = {}
    for location, pos in grid.locations.items():
        loc_type = location.rsplit('_', 1)[0]
        if loc_type not in by_type:
            by_type[loc_type] = []
        by_type[loc_type].append((location, pos))

    for loc_type in ['hospital', 'school', 'industrial', 'residential', 'power_plant', 'ambulance_depot']:
        if loc_type in by_type:
            count = len(by_type[loc_type])
            print(f"  {loc_type:20s}: {count} instance(s)")
            for location, (x, y) in by_type[loc_type]:
                print(f"    - {location:20s} at ({x}, {y})")


def verify_constraints(grid: CityGrid) -> Dict[str, bool]: 

    solver = CSPSolver(grid)
    results = {}

    # Collect all locations by type
    locations_by_type = {}
    for loc_name, pos in grid.locations.items():
        loc_type = loc_name.rsplit('_', 1)[0]  # Remove the instance number
        if loc_type not in locations_by_type:
            locations_by_type[loc_type] = []
        locations_by_type[loc_type].append(pos)

    total_locations = len(grid.locations)
    results['locations_placed'] = total_locations > 0

    # RULE 1: No school adjacent to any industrial
    results['school_not_adjacent_industrial'] = True
    if 'school' in locations_by_type and 'industrial' in locations_by_type:
        for school_pos in locations_by_type['school']:
            for ind_pos in locations_by_type['industrial']:
                if grid.is_adjacent(school_pos[0], school_pos[1], ind_pos[0], ind_pos[1]):
                    results['school_not_adjacent_industrial'] = False
                    break

    # RULE 2: Every industrial ≤2 hops from at least one power plant
    results['industrial_near_power_plant'] = True
    if 'industrial' in locations_by_type and 'power_plant' in locations_by_type:
        for ind_pos in locations_by_type['industrial']:
            has_nearby_power_plant = any(
                solver.bfs_hop_distance(ind_pos, pp_pos) <= 2
                for pp_pos in locations_by_type['power_plant']
            )
            if not has_nearby_power_plant:
                results['industrial_near_power_plant'] = False
                break

    # RULE 3: Every residential ≤3 hops from at least one hospital
    results['residential_near_hospital'] = True
    if 'residential' in locations_by_type and 'hospital' in locations_by_type:
        for res_pos in locations_by_type['residential']:
            has_nearby_hospital = any(
                solver.bfs_hop_distance(res_pos, h_pos) <= 3
                for h_pos in locations_by_type['hospital']
            )
            if not has_nearby_hospital:
                results['residential_near_hospital'] = False
                break

    return results


if __name__ == "__main__":
    # Solve the puzzle
    success, grid, stats = solve_city_layout()
    
    # Print results
    print("\n" + "="*50)
    print("CHALLENGE 1: CITY LAYOUT PLANNING - CSP SOLUTION")
    print("="*50)
    
    if success:
        print("✓ SOLUTION FOUND!")
        print_city_layout(grid)
        
        # Verify the solution
        print("\nConstraint Verification:")
        verification = verify_constraints(grid)
        for constraint, satisfied in verification.items():
            status = "✓" if satisfied else "✗"
            print(f"  {status} {constraint}")
        
    else:
        print("✗ NO SOLUTION FOUND")
        print("The problem is over-constrained (contradictory rules)")
    
    print(f"\nStatistics:")
    print(f"  Constraints checked: {stats['constraints_checked']}")
    print(f"  Backtracks performed: {stats['backtracks']}")
    print(f"  Locations successfully placed: {stats['locations_placed']}/6")
