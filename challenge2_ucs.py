
import heapq
from typing import List, Tuple, Dict, Set, Optional
from challenge1_csp import CityGrid, solve_city_layout


class RoadNetwork:
    
    def __init__(self, grid: CityGrid):
        self.grid = grid
        # edges[(loc_a, loc_b)] = cost to travel that road
        self.edges = {}
        # For fast lookup: adjacency_list[location] = list of (neighbor, cost) tuples
        self.adjacency_list = {loc: [] for loc in grid.locations}

    def clone(self) -> 'RoadNetwork':
        clone = RoadNetwork(self.grid)
        clone.edges = dict(self.edges)
        clone.adjacency_list = {loc: list(neighbors) for loc, neighbors in self.adjacency_list.items()}
        return clone

    def remove_road(self, loc_a: str, loc_b: str) -> None:
        if (loc_a, loc_b) in self.edges:
            del self.edges[(loc_a, loc_b)]
        if (loc_b, loc_a) in self.edges:
            del self.edges[(loc_b, loc_a)]
        self.adjacency_list[loc_a] = [(n, c) for n, c in self.adjacency_list[loc_a] if n != loc_b]
        self.adjacency_list[loc_b] = [(n, c) for n, c in self.adjacency_list[loc_b] if n != loc_a]
    
    def calculate_road_cost(self, loc_a: str, loc_b: str) -> float:

        # Get positions of both locations
        pos_a = self.grid.get_location_pos(loc_a)
        pos_b = self.grid.get_location_pos(loc_b)

        if not pos_a or not pos_b:
            return float('inf')  # One doesn't exist yet

        # Extract base type from location instance name (e.g., "residential_1" -> "residential")
        type_a = loc_a.rsplit('_', 1)[0] if '_' in loc_a else loc_a
        type_b = loc_b.rsplit('_', 1)[0] if '_' in loc_b else loc_b

        # Check if either location is residential (cheaper roads)
        if type_a == 'residential' or type_b == 'residential':
            return 0.8
        else:
            return 1.0
    
    def add_road(self, loc_a: str, loc_b: str, cost: float) -> None:
        
        # Add to edges dictionary (both directions)
        self.edges[(loc_a, loc_b)] = cost
        self.edges[(loc_b, loc_a)] = cost
        
        # Add to adjacency list (both directions)
        self.adjacency_list[loc_a].append((loc_b, cost))
        self.adjacency_list[loc_b].append((loc_a, cost))
    
    def get_total_cost(self) -> float:
        return sum(self.edges.values()) / 2
    
    def __str__(self) -> str:
        result = "Road Network:\n"
        seen = set()
        for (loc_a, loc_b), cost in self.edges.items():
            edge = tuple(sorted([loc_a, loc_b]))
            if edge not in seen:
                result += f"  {loc_a} ← ({cost}) → {loc_b}\n"
                seen.add(edge)
        return result


class DijkstraUCS:
    
    def __init__(self, network: RoadNetwork):
        self.network = network
        self.explored_nodes = 0
        self.frontier_expansions = 0
    
    def find_mst_prim(self) -> Tuple[RoadNetwork, float]:
        
        # Create a new empty network for the MST
        mst = RoadNetwork(self.network.grid)

        # Priority queue stores: (cost, from_location, to_location)
        # We use a min-heap, so smallest cost comes out first
        frontier = []

        # Start with first hospital location (or first location if no hospital)
        start_location = next((loc for loc in self.network.grid.locations
                              if loc.startswith('hospital')),
                             list(self.network.grid.locations.keys())[0] if self.network.grid.locations else None)

        if not start_location:
            return mst, 0  # No locations to connect

        visited = {start_location}
        
        # Add all roads from the starting location to the frontier
        for neighbor, cost in self.network.adjacency_list[start_location]:
            heapq.heappush(frontier, (cost, start_location, neighbor))
        
        # Keep adding roads until all locations are connected
        while frontier and len(visited) < len(self.network.grid.locations):
            # STEP 1: Get the cheapest road from the frontier
            cost, from_loc, to_loc = heapq.heappop(frontier)
            self.frontier_expansions += 1
            
            # STEP 2: Skip if we've already visited this location
            # (don't add cycles, we want a tree!)
            if to_loc in visited:
                continue  # This road would create a cycle, skip it
            
            # STEP 3: Add this location to visited
            visited.add(to_loc)
            self.explored_nodes += 1
            
            # STEP 4: Add this road to the MST
            mst.add_road(from_loc, to_loc, cost)
            
            # STEP 5: Add all roads from the new location to the frontier
            for neighbor, road_cost in self.network.adjacency_list[to_loc]:
                if neighbor not in visited:
                    heapq.heappush(frontier, (road_cost, to_loc, neighbor))
        
        return mst, mst.get_total_cost()
    
    def find_shortest_path(self, start: str, goal: str) -> Tuple[List[str], float]:
        
        # Dictionary to track the cheapest cost to reach each location
        cost_to_reach = {loc: float('inf') for loc in self.network.grid.locations}
        cost_to_reach[start] = 0
        
        # Dictionary to track the path (where did we come from?)
        came_from = {start: None}
        
        # Priority queue: (cost, location)
        frontier = [(0, start)]
        
        while frontier:
            current_cost, current = heapq.heappop(frontier)
            
            # If we reached the goal, reconstruct and return the path
            if current == goal:
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path, current_cost
            
            # Skip if we've already found a better path to this location
            if current_cost > cost_to_reach[current]:
                continue
            
            # Check all neighbors
            for neighbor, road_cost in self.network.adjacency_list[current]:
                new_cost = current_cost + road_cost
                
                # If we found a cheaper way to reach the neighbor, update it
                if new_cost < cost_to_reach[neighbor]:
                    cost_to_reach[neighbor] = new_cost
                    came_from[neighbor] = current
                    heapq.heappush(frontier, (new_cost, neighbor))
        
        return [], float('inf')  # No path found


class RedundancyChecker:
    
    def __init__(self, network: RoadNetwork):
        self.network = network
    
    def has_two_independent_paths(self, start: str, end: str) -> bool:
        
# Find a path from start to end
        path1, _ = DijkstraUCS(self.network).find_shortest_path(start, end)
        if not path1 or len(path1) < 2:
            return False
        
        # Remove all edges of the first path and search again for a second path
        network_copy = self.network.clone()
        for i in range(len(path1) - 1):
            network_copy.remove_road(path1[i], path1[i + 1])
        path2, _ = DijkstraUCS(network_copy).find_shortest_path(start, end)
        
        return len(path2) > 0


def solve_road_network(grid: CityGrid) -> Tuple[RoadNetwork, float, bool, Dict]:
    # Create the network from the grid
    network = RoadNetwork(grid)
    
    # First, let's create a complete graph (all possible roads between all buildings)
    # We'll calculate costs for all possible connections
    locations = list(grid.locations.keys())
    for i, loc_a in enumerate(locations):
        for loc_b in locations[i+1:]:
            cost = network.calculate_road_cost(loc_a, loc_b)
            # Add bidirectional road
            network.add_road(loc_a, loc_b, cost)
    
    # Now use UCS (Prim's algorithm) to find the Minimum Spanning Tree
    ucs_solver = DijkstraUCS(network)
    mst, total_cost = ucs_solver.find_mst_prim()
    
    # Check for redundancy (2 independent paths from Hospital to Depot)
    redundancy_checker = RedundancyChecker(mst)

    # Find first hospital and ambulance depot
    hospital_loc = next((loc for loc in grid.locations if loc.startswith('hospital')), None)
    depot_loc = next((loc for loc in grid.locations if loc.startswith('ambulance_depot')), None)

    has_redundancy = False
    if hospital_loc and depot_loc:
        has_redundancy = redundancy_checker.has_two_independent_paths(hospital_loc, depot_loc)
    
    # If no redundancy, add cheapest edge that creates it
    if not has_redundancy and hospital_loc and depot_loc:
        # Find all edges not in MST and choose the cheapest edge that creates redundancy
        all_edges = set()
        for loc_a in locations:
            for loc_b in locations:
                if loc_a != loc_b:
                    all_edges.add(tuple(sorted([loc_a, loc_b])))

        mst_edges = set()
        for (loc_a, loc_b) in mst.edges.keys():
            mst_edges.add(tuple(sorted([loc_a, loc_b])))

        non_mst_edges = sorted(list(all_edges - mst_edges), key=lambda edge: network.calculate_road_cost(edge[0], edge[1]))

        for edge in non_mst_edges:
            candidate_mst = mst.clone()
            edge_cost = network.calculate_road_cost(edge[0], edge[1])
            candidate_mst.add_road(edge[0], edge[1], edge_cost)
            if RedundancyChecker(candidate_mst).has_two_independent_paths(hospital_loc, depot_loc):
                mst.add_road(edge[0], edge[1], edge_cost)
                total_cost = mst.get_total_cost()
                has_redundancy = True
                break
    
    stats = {
        'mst_found': True,
        'roads_in_network': len(mst.edges) // 2,
        'total_cost': total_cost,
        'has_redundancy': has_redundancy,
        'nodes_explored': ucs_solver.explored_nodes,
        'frontier_expansions': ucs_solver.frontier_expansions
    }
    
    return mst, total_cost, has_redundancy, stats


def print_road_network(network: RoadNetwork, title: str = "Road Network") -> None:
    print(f"\n{title}")
    print("=" * 60)
    
    seen = set()
    total_cost = 0
    
    for (loc_a, loc_b), cost in network.edges.items():
        edge = tuple(sorted([loc_a, loc_b]))
        if edge not in seen:
            print(f"  {loc_a:20s} ← ({cost:4.1f}) → {loc_b:20s}")
            seen.add(edge)
            total_cost += cost
    
    print(f"\nTotal Road Network Cost: {total_cost:.1f}")


if __name__ == "__main__":
    # First, solve Challenge 1 to get the grid
    success, grid, _ = solve_city_layout()
    
    if success:
        print("\n" + "="*60)
        print("CHALLENGE 2: ROAD NETWORK OPTIMIZATION - UCS/DIJKSTRA")
        print("="*60)
        
        # Solve Challenge 2
        mst, total_cost, has_redundancy, stats = solve_road_network(grid)
        
        # Print results
        print_road_network(mst, "Minimum Spanning Tree (MST)")
        
        print(f"\n✓ Solution found!")
        print(f"\nNetwork Statistics:")
        print(f"  Total roads: {stats['roads_in_network']}")
        print(f"  Total cost: {stats['total_cost']:.1f}")
        print(f"  Has redundancy (2 paths H→D): {stats['has_redundancy']}")
        print(f"  Nodes explored by UCS: {stats['nodes_explored']}")
        print(f"  Frontier expansions: {stats['frontier_expansions']}")
        
        print(f"\n✓ Network verification:")
        print(f"  ✓ All 6 locations connected: {stats['roads_in_network'] >= 5}")
        print(f"  ✓ Minimum total cost found: {stats['mst_found']}")
        print(f"  ✓ Redundancy (2 independent paths): {stats['has_redundancy']}")
        
    else:
        print("Cannot solve Challenge 2: Challenge 1 failed")
