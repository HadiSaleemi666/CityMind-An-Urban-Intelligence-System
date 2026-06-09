

import heapq
import math
import random
from typing import List, Tuple, Dict, Set, Optional
from challenge1_csp import CityGrid, solve_city_layout
from challenge2_ucs import RoadNetwork, solve_road_network


class AStarRouter:
    
    def __init__(self, network: RoadNetwork, grid: CityGrid):
        
        self.network = network
        self.grid = grid
        self.blocked_roads = set()  # Roads that are flooded/blocked
        self.nodes_explored = 0
        self.path_distance = 0
    
    def heuristic(self, current_location: str, goal_location: str) -> float:
     

        # Get positions
        pos_current = self.grid.get_location_pos(current_location)
        pos_goal = self.grid.get_location_pos(goal_location)

        if not pos_current or not pos_goal:
            return float('inf')  # Invalid location, return infinity

        # Euclidean distance
        distance = math.sqrt(
            (pos_current[0] - pos_goal[0])**2 +
            (pos_current[1] - pos_goal[1])**2
        )

        # Multiply by minimum road cost (0.8) to account for actual costs
        # This keeps the heuristic admissible (never overestimates)
        return distance * 0.8
    
    def find_path(self, start: str, goal: str) -> Tuple[List[str], float]:
        
        # g(n) = actual cost from start to each location
        g_score = {loc: float('inf') for loc in self.network.grid.locations}
        g_score[start] = 0
        
        # h(n) = heuristic estimate from each location to goal
        h_score = {loc: self.heuristic(loc, goal) for loc in self.network.grid.locations}
        
        # f(n) = g(n) + h(n) = estimated total cost to goal through each location
        f_score = {loc: float('inf') for loc in self.network.grid.locations}
        f_score[start] = h_score[start]
        
        # came_from = where did we come from to reach this location?
        came_from = {start: None}
        
        # open_list = priority queue of locations to explore
        # Stored as (f_score, location)
        open_list = [(f_score[start], start)]
        open_set = {start}  # For fast lookup
        
        # closed_set = locations we've already explored
        closed_set = set()
        
        while open_list:
            # STEP 1: Get the location with lowest f(n)
            current_f, current = heapq.heappop(open_list)
            open_set.remove(current)
            
            # STEP 2: If this is the goal, reconstruct path and return
            if current == goal:
                path = []
                node = goal
                while node is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                self.path_distance = len(path) - 1  # Number of edges
                return path, g_score[goal]
            
            # STEP 3: Mark as explored
            closed_set.add(current)
            self.nodes_explored += 1
            
            # STEP 4: Check all neighbors
            for neighbor, road_cost in self.network.adjacency_list[current]:
                # Skip blocked roads (flooded)
                if (current, neighbor) in self.blocked_roads or \
                   (neighbor, current) in self.blocked_roads:
                    continue
                
                # Skip if already explored
                if neighbor in closed_set:
                    continue
                
                # Calculate new g(n)
                new_g = g_score[current] + road_cost
                
                # If we found a cheaper path to this neighbor, update it
                if new_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = new_g
                    f_score[neighbor] = g_score[neighbor] + h_score[neighbor]
                    
                    # Add to open list if not already there
                    if neighbor not in open_set:
                        heapq.heappush(open_list, (f_score[neighbor], neighbor))
                        open_set.add(neighbor)
        
        return [], float('inf')  # No path found
    
    def block_road(self, location_a: str, location_b: str) -> None:
        self.blocked_roads.add((location_a, location_b))
        self.blocked_roads.add((location_b, location_a))
    
    def unblock_road(self, location_a: str, location_b: str) -> None:
        self.blocked_roads.discard((location_a, location_b))
        self.blocked_roads.discard((location_b, location_a))


class EmergencySimulation:
    
    def __init__(self, router: AStarRouter, grid: CityGrid):
        self.router = router
        self.grid = grid
        self.civilians = []
        # Start at first ambulance depot location instance
        ambulance_depot_loc = next((loc for loc in grid.locations if loc.startswith('ambulance_depot')),
                                   list(grid.locations.keys())[0] if grid.locations else None)
        self.team_position = ambulance_depot_loc if ambulance_depot_loc else 'ambulance_depot'
        self.rescued_civilians = []
        self.events = []
        self.current_step = 0
    
    def add_civilian(self, location: str) -> None:
        if location not in self.civilians:
            self.civilians.append(location)
    
    def simulate_step(self) -> Dict:

        self.current_step += 1
        step_events = []
        
        # STEP 1: Random road flooding (simulate disasters)
        if random.random() < 0.15 and self.current_step > 2:  # 15% chance after step 2
            # Pick two random locations and flood the road
            locations = list(self.grid.locations.keys())
            if len(locations) >= 2:
                loc_a, loc_b = random.sample(locations, 2)
                self.router.block_road(loc_a, loc_b)
                step_events.append({
                    'type': 'flood',
                    'road': f"{loc_a} ↔ {loc_b}",
                    'message': f"Road flooded between {loc_a} and {loc_b}!"
                })
        
        # STEP 2: Random civilian appearance
        if random.random() < 0.1:  # 10% chance
            locations = [loc for loc in self.grid.locations.keys()
                        if not loc.startswith('ambulance_depot') and not loc.startswith('hospital')]
            if locations:
                new_civilian_loc = random.choice(locations)
                if new_civilian_loc not in self.rescued_civilians and \
                   new_civilian_loc not in self.civilians:
                    self.add_civilian(new_civilian_loc)
                    step_events.append({
                        'type': 'new_civilian',
                        'location': new_civilian_loc,
                        'message': f"New civilian at {new_civilian_loc}!"
                    })
        
        # STEP 3: Route to nearest unrescued civilian
        unrescued = [c for c in self.civilians if c not in self.rescued_civilians]

        # Find first hospital location
        hospital_loc = next((loc for loc in self.grid.locations if loc.startswith('hospital')), None)

        if unrescued and hospital_loc:
            # Always try to rescue unrescued civilians, even if at hospital
            nearest_civilian = min(unrescued,
                                  key=lambda c: self.router.heuristic(self.team_position, c))

            # Find path to that civilian
            path, cost = self.router.find_path(self.team_position, nearest_civilian)

            if path:
                # Take one step along the path
                old_position = self.team_position
                next_location = path[1] if len(path) > 1 else nearest_civilian
                self.team_position = next_location
                step_events.append({
                    'type': 'movement',
                    'from': old_position,
                    'to': next_location,
                    'target': nearest_civilian,
                    'message': f"Routed to {nearest_civilian}: moved to {next_location}"
                })

                # Check if we reached the civilian
                if next_location == nearest_civilian:
                    self.civilians.remove(nearest_civilian)
                    self.rescued_civilians.append(nearest_civilian)
                    step_events.append({
                        'type': 'rescue',
                        'location': nearest_civilian,
                        'message': f"Rescued civilian at {nearest_civilian}!"
                    })
            else:
                step_events.append({
                    'type': 'error',
                    'message': "No path found to civilian! Checking alternate route..."
                })
        
        # STEP 4: If at a civilian location, rescue them
        if self.team_position in self.civilians:
            if self.team_position not in self.rescued_civilians:
                self.civilians.remove(self.team_position)
                self.rescued_civilians.append(self.team_position)
                step_events.append({
                    'type': 'rescue',
                    'location': self.team_position,
                    'message': f"Rescued civilian at {self.team_position}!"
                })
        
        # STEP 5: Return to hospital only if ALL civilians rescued (no unrescued remain)
        unrescued_remaining = [c for c in self.civilians if c not in self.rescued_civilians]
        if not unrescued_remaining and hospital_loc and self.team_position != hospital_loc:
            path, cost = self.router.find_path(self.team_position, hospital_loc)
            if path and len(path) > 1:
                next_location = path[1]
                self.team_position = next_location
                step_events.append({
                    'type': 'returning',
                    'message': f"Returning to hospital: moved to {next_location}"
                })
        
        self.events.append({
            'step': self.current_step,
            'team_position': self.team_position,
            'events': step_events,
            'civilians_rescued': len(self.rescued_civilians),
            'civilians_remaining': len(self.civilians)
        })
        
        return {
            'step': self.current_step,
            'team_position': self.team_position,
            'events': step_events,
            'civilians_rescued': len(self.rescued_civilians),
            'civilians_remaining': len(self.civilians)
        }


def solve_emergency_routing(grid: CityGrid, network: RoadNetwork) -> Tuple[EmergencySimulation, List[Dict]]:

    # Create the A* router
    router = AStarRouter(network, grid)

    # Create the simulation
    simulation = EmergencySimulation(router, grid)

    # Add some initial civilians for rescue at random locations
    # Exclude ambulance depot and hospital from civilian locations
    available_locations = [loc for loc in grid.locations.keys()
                          if not loc.startswith('ambulance_depot') and not loc.startswith('hospital')]

    # Randomly select 3 locations for civilians (or fewer if not enough locations)
    if available_locations:
        num_civilians = min(3, len(available_locations))
        civilian_locations = random.sample(available_locations, num_civilians)
        for loc in civilian_locations:
            simulation.add_civilian(loc)

    return simulation, simulation.events


def print_simulation_results(simulation: EmergencySimulation) -> None:
    
    print("\n" + "="*70)
    print("CHALLENGE 4: EMERGENCY ROUTING - A* SEARCH SIMULATION")
    print("="*70)
    
    for event_log in simulation.events:
        step = event_log['step']
        position = event_log['team_position']
        rescued = event_log['civilians_rescued']
        remaining = event_log['civilians_remaining']
        
        print(f"\nStep {step:2d}: Team at {position:20s} | "
              f"Rescued: {rescued}/3 | Remaining: {remaining}")
        
        for event in event_log['events']:
            event_type = event['type']
            message = event['message']
            
            if event_type == 'flood':
                print(f"  ⚠️  {message}")
            elif event_type == 'new_civilian':
                print(f"  👤 {message}")
            elif event_type == 'rescue':
                print(f"  ✓ {message}")
            elif event_type == 'movement':
                print(f"  → {message}")
            elif event_type == 'returning':
                print(f"  ← {message}")
            elif event_type == 'error':
                print(f"  ✗ {message}")
    
    print("\n" + "="*70)
    print("SIMULATION SUMMARY")
    print("="*70)
    print(f"Total steps completed: {simulation.current_step}")
    print(f"Total civilians rescued: {len(simulation.rescued_civilians)}")
    print(f"Civilians remaining (missing): {len(simulation.civilians)}")
    print(f"Final team position: {simulation.team_position}")
    print(f"Total nodes explored by A*: {simulation.router.nodes_explored}")


if __name__ == "__main__":
    # First, solve Challenges 1 and 2
    success1, grid, _ = solve_city_layout()
    
    if success1:
        network, _, _, _ = solve_road_network(grid)
        
        # Now solve Challenge 4
        simulation, events = solve_emergency_routing(grid, network)
        
        # Print results
        print_simulation_results(simulation)
        
    else:
        print("Cannot solve Challenge 4: Challenge 1 failed")
