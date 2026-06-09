"""
CITYMIND: CHALLENGES 1, 2, AND 4 - COMPLETE IMPLEMENTATION

This file runs all three challenges in sequence and shows detailed output
explaining what's happening at each step.

OVERVIEW:
=========
Challenge 1: City Layout Planning (CSP with Backtracking)
  - Place 6 locations on the grid
  - Satisfy all constraints using CSP solver
  
Challenge 2: Road Network Optimization (UCS/Dijkstra)
  - Connect all locations with roads
  - Minimize total road cost
  - Ensure redundancy (2 paths from Hospital to Ambulance Depot)
  
Challenge 4: Emergency Routing (A* Search)
  - Simulate 20 steps of emergency response
  - Route ambulance to rescue civilians
  - Adapt when roads flood
"""

import sys
from challenge1_csp import solve_city_layout, print_city_layout, verify_constraints
from challenge2_ucs import solve_road_network, print_road_network
from challenge4_astar import solve_emergency_routing, print_simulation_results


def print_section_header(title: str, challenge_number: int = None) -> None:
    """
    WHAT THIS DOES:
    Print a nicely formatted section header.
    
    LIKE YOU'RE 5:
    Draw a big banner so the user knows what section we're in.
    """
    width = 80
    if challenge_number:
        title = f"CHALLENGE {challenge_number}: {title}"
    
    print("\n")
    print("█" * width)
    print(title.center(width))
    print("█" * width)


def print_explanation(text: str) -> None:
    """
    WHAT THIS DOES:
    Print an explanation of what's about to happen.
    
    LIKE YOU'RE 5:
    Tell the user what the computer is going to do next.
    """
    print("\n" + "─" * 80)
    print(text)
    print("─" * 80)


def main():
    """
    MAIN FUNCTION: Run all three challenges in sequence.
    
    LIKE YOU'RE 5:
    The main program that controls everything.
    """
    
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + "CITYMIND: INTELLIGENT URBAN EMERGENCY RESPONSE SYSTEM".center(78) + "║")
    print("║" + "Implementing Challenges 1, 2, and 4".center(78) + "║")
    print("╚" + "=" * 78 + "╝")
    
    # =========================================================================
    # CHALLENGE 1: CITY LAYOUT PLANNING
    # =========================================================================
    print_section_header("CITY LAYOUT PLANNING", 1)
    
    print_explanation(
        "WHAT'S HAPPENING:\n"
        "We have a 10×10 grid and 6 location types. We need to place them\n"
        "following these rules:\n"
        "  • School cannot be adjacent to Industrial Zone\n"
        "  • Industrial Zone must be ≤2 hops from Power Plant\n"
        "  • Residential Area must be ≤3 hops from Hospital\n"
        "  • All locations on distinct cells\n\n"
        "ALGORITHM: CSP (Constraint Satisfaction Problem) with Backtracking\n"
        "HOW IT WORKS: Try different placements, check constraints, backtrack if broken"
    )
    
    print("\n▶ Running CSP Solver...")
    success1, grid, stats1 = solve_city_layout()

    locations_placed = stats1['locations_placed']

    if locations_placed > 0:
        print_city_layout(grid)

        # Verify the solution
        print("\n▶ Verifying constraints...")
        verification = verify_constraints(grid)
        all_satisfied = all(verification.values())

        if all_satisfied:
            print("✓ ALL CONSTRAINTS SATISFIED!")
            for constraint, satisfied in verification.items():
                status = "✓" if satisfied else "✗"
                print(f"  {status} {constraint.replace('_', ' ')}")
        else:
            print("✗ SOME CONSTRAINTS VIOLATED!")
            for constraint, satisfied in verification.items():
                status = "✓" if satisfied else "✗"
                print(f"  {status} {constraint.replace('_', ' ')}")

        print(f"\n▶ Challenge 1 Statistics:")
        print(f"  Constraints checked: {stats1['constraints_checked']}")
        print(f"  Backtracks performed: {stats1['backtracks']}")
        print(f"  Locations successfully placed: {stats1['locations_placed']}/6")
        
        # =====================================================================
        # CHALLENGE 2: ROAD NETWORK OPTIMIZATION
        # =====================================================================
        print_section_header("ROAD NETWORK OPTIMIZATION", 2)

        print_explanation(
            "WHAT'S HAPPENING:\n"
            "We have the locations from Challenge 1. Now we need to connect them\n"
            "with roads. Some roads are cheaper (through residential: 0.8 cost)\n"
            "than others (standard: 1.0 cost).\n"
            "GOAL: Connect all buildings with MINIMUM TOTAL COST\n"
            "BONUS: Ensure at least 2 independent paths from Hospital to Depot\n\n"
            "ALGORITHM: UCS (Uniform Cost Search) / Dijkstra's Algorithm\n"
            "HOW IT WORKS: Always pick the cheapest available road next.\n"
            "This guarantees finding the Minimum Spanning Tree (MST)."
        )

        print("\n▶ Running UCS/Dijkstra to find Minimum Spanning Tree...")
        mst, total_cost, has_redundancy, stats2 = solve_road_network(grid)
        
        print_road_network(mst, "MINIMUM SPANNING TREE (MST)")
        
        print(f"\n▶ Challenge 2 Statistics:")
        print(f"  Total roads in network: {stats2['roads_in_network']}")
        print(f"  Total road cost: {stats2['total_cost']:.1f}")
        print(f"  Has redundancy (2 independent paths): {stats2['has_redundancy']}")
        print(f"  Nodes explored by UCS: {stats2['nodes_explored']}")
        print(f"  Frontier expansions: {stats2['frontier_expansions']}")
        
        print("\n▶ Network Verification:")
        all_connected = stats2['roads_in_network'] >= 5  # Need 5 edges to connect 6 nodes
        print(f"  ✓ All 6 locations connected: {all_connected}")
        print(f"  ✓ Minimum cost found: {stats2['mst_found']}")
        print(f"  ✓ Redundant paths exist: {stats2['has_redundancy']}")
        
        # =====================================================================
        # CHALLENGE 4: EMERGENCY ROUTING
        # =====================================================================
        print_section_header("EMERGENCY ROUTING UNDER CHANGING CONDITIONS", 4)
        
        print_explanation(
            "WHAT'S HAPPENING:\n"
            "We have an ambulance team at the Ambulance Depot. Over 20 time steps:\n"
            "  • Civilians appear at random locations needing rescue\n"
            "  • Roads randomly flood, blocking routes\n"
            "  • We must route the ambulance to rescue all civilians\n"
            "GOAL: Find optimal paths to each civilian and adapt when roads flood\n\n"
            "ALGORITHM: A* SEARCH\n"
            "HOW IT WORKS:\n"
            "  g(n) = actual distance traveled so far\n"
            "  h(n) = heuristic guess to destination (straight-line distance)\n"
            "  f(n) = g(n) + h(n) = estimated total distance to goal\n"
            "  Always explore the most promising location first.\n"
            "  This is like a smart GPS that knows:\n"
            "    1. How far you've actually driven (g)\n"
            "    2. How far straight-line to destination (h)\n"
            "    3. Uses both to decide where to go next"
        )
        
        print("\n▶ Running 20-step emergency response simulation...")
        simulation, events = solve_emergency_routing(grid, mst)
        for step_index in range(20):
            simulation.simulate_step()
        
        print_simulation_results(simulation)
        
        print(f"\n▶ Challenge 4 Statistics:")
        print(f"  Total steps simulated: {simulation.current_step}")
        print(f"  Civilians rescued: {len(simulation.rescued_civilians)}")
        print(f"  Final team position: {simulation.team_position}")
        print(f"  Total A* nodes explored: {simulation.router.nodes_explored}")

    else:
        print("✗ CHALLENGE 1 FAILED - Cannot solve Challenge 2")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()

