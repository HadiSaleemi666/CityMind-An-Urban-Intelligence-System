"""
CITYMIND VISUAL INTERFACE - FLASK BACKEND
All 5 challenges integrated.

CHALLENGE PIPELINE ORDER:
  1  CSP          → places 6 buildings on the grid
  2  UCS/Dijkstra → finds minimum-cost road network (MST)
  3  Genetic Algo → places 3 ambulances for maximum coverage
  5  Crime ML     → predicts risk per location, adjusts road costs
  4  A* Search    → runs 20-step emergency routing on risk-adjusted network

EXPLANATION LIKE YOU'RE 5:
  Think of this file as the "brain" of the system.
  The frontend (what you see) is the "eyes and hands."
  When the user clicks a button the frontend asks the brain a question,
  the brain runs the right algorithm, and sends back numbers the
  frontend uses to draw on the screen.
"""

from flask import Flask, render_template, jsonify, request
from flask_cors import CORS

# ── Challenge solvers ─────────────────────────────────────────────
from challenge1_csp   import solve_city_layout, verify_constraints
from challenge2_ucs   import solve_road_network
from challenge3_ga    import solve_ambulance_placement
from challenge4_astar import solve_emergency_routing
from challenge5_crime import solve_crime_prediction

# ── Flask setup ───────────────────────────────────────────────────
app = Flask(__name__, template_folder='.', static_folder='.')
CORS(app)


# ══════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ══════════════════════════════════════════════════════════════════

class SimulationState:
    """
    WHAT THIS DOES:
    One object that holds everything the server needs to remember between
    HTTP requests.  Flask handles each request in isolation, so we keep
    the solved state here at module level.

    LIKE YOU'RE 5:
    It's a save-game file.  After we solve a challenge we write the answer
    here so the next request can read it without re-solving from scratch.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        # ── Challenge 1 ──────────────────────────────────────────
        self.grid          = None   # CityGrid with 6 locations placed
        self.stats1        = {}     # CSP diagnostics

        # ── Challenge 2 ──────────────────────────────────────────
        self.mst           = None   # RoadNetwork (Minimum Spanning Tree)
        self.stats2        = {}     # UCS diagnostics

        # ── Challenge 3 ──────────────────────────────────────────
        # placement  : list of (x, y) tuples – one per ambulance
        # coverage_* : raw count and percentage of cells covered
        self.placement     = []
        self.coverage_count = 0
        self.coverage_pct  = 0.0
        self.stats3        = {}     # GA diagnostics

        # ── Challenge 5 ──────────────────────────────────────────
        # predictor        : trained CrimePredictor object
        # adjusted_network : MST with risk-multiplied edge costs
        # location_risk    : dict  location_name → 'Low'|'Medium'|'High'
        # cell_risk_map    : dict  "x,y" → 0–100  integer for heatmap
        self.predictor         = None
        self.adjusted_network  = None
        self.location_risk     = {}
        self.cell_risk_map     = {}
        self.stats5            = {}

        # ── Challenge 4 ──────────────────────────────────────────
        self.simulation    = None   # EmergencySimulation instance
        self.step          = 0      # current step (0–20)
        self.all_events    = []

        # ── Meta ─────────────────────────────────────────────────
        self.is_solved     = False  # True once /api/init succeeds


state = SimulationState()


# ══════════════════════════════════════════════════════════════════
# SERIALISATION HELPERS
# ══════════════════════════════════════════════════════════════════

def _symbol(location_type):
    """Return the emoji for a location type string."""
    if location_type:
        location_type = location_type.rsplit('_', 1)[0]
    return {
        'hospital':        '🏥',
        'school':          '🏫',
        'industrial':      '⚙️',
        'residential':     '🏠',
        'power_plant':     '⚡',
        'ambulance_depot': '🚑',
        'empty':           '.',
    }.get(location_type, '?')


def grid_to_dict():
    """
    WHAT THIS DOES:
    Converts the CityGrid (Challenge 1 output) into a plain dict the
    frontend can receive as JSON.

    WHAT THE FRONTEND GETS:
      {
        size: 10,
        cells: [
          { x:0, y:0, type:'industrial', symbol:'⚙️' },
          { x:0, y:1, type:'empty',      symbol:'.'  },
          ...
        ]
      }
    """
    if not state.grid:
        return None

    cells = []
    for x in range(state.grid.size):
        for y in range(state.grid.size):
            ct = state.grid.grid[x][y]
            cells.append({
                'x':      x,
                'y':      y,
                'type':   ct if ct else 'empty',
                'symbol': _symbol(ct),
            })

    return {'size': state.grid.size, 'cells': cells}


def roads_to_dict():
    """
    WHAT THIS DOES:
    Converts the active road network to a list of edge descriptors.

    WHY TWO POSSIBLE NETWORKS:
    After Challenge 5 runs, roads get risk-adjusted costs.  We always
    send the most up-to-date network: adjusted (Ch5) if available,
    otherwise the plain MST (Ch2).

    WHAT THE FRONTEND GETS PER ROAD:
      {
        from:'hospital', to:'school',
        cost: 2.5,          ← risk-adjusted if Ch5 done, else base
        base_cost: 1.0,     ← original MST cost always present
        risk_label:'High',  ← set when Ch5 ran, else ''
        x1,y1,x2,y2,        ← pixel coordinates for canvas line
        blocked: false       ← true when A* has blocked this road
      }
    """
    if not state.mst:
        return []

    # Use risk-adjusted network if available, raw MST otherwise
    active_net = state.adjusted_network if state.adjusted_network else state.mst

    blocked_roads = set()
    if state.simulation and hasattr(state.simulation.router, 'blocked_roads'):
        blocked_roads = state.simulation.router.blocked_roads

    roads = []
    seen  = set()

    for (loc_a, loc_b), cost in active_net.edges.items():
        edge = tuple(sorted([loc_a, loc_b]))
        if edge in seen:
            continue
        seen.add(edge)

        pos_a = state.grid.locations.get(loc_a)
        pos_b = state.grid.locations.get(loc_b)
        if not pos_a or not pos_b:
            continue

        base_cost = state.mst.edges.get((loc_a, loc_b), cost)
        blocked   = (loc_a, loc_b) in blocked_roads or \
                    (loc_b, loc_a) in blocked_roads

        roads.append({
            'from':       loc_a,
            'to':         loc_b,
            'cost':       round(cost, 4),
            'base_cost':  round(base_cost, 4),
            'risk_label': state.location_risk.get(loc_a, ''),
            'x1': pos_a[0], 'y1': pos_a[1],
            'x2': pos_b[0], 'y2': pos_b[1],
            'blocked': blocked,
        })

    return roads


def ambulances_to_dict():
    """
    WHAT THIS DOES:
    Converts Challenge 3 GA placement into a list the frontend uses to
    draw coverage circles on the canvas.

    WHAT THE FRONTEND GETS PER AMBULANCE:
      { id:1, x:3, y:7, coverage_radius:3, label:'Ambulance 1' }

    WHY coverage_radius IS FIXED AT 3:
    The GA optimised for radius=3.0 (Euclidean).  The frontend draws a
    circle of that radius (in cell units) so the shaded area matches.
    """
    return [
        {
            'id':               i + 1,
            'x':                x,
            'y':                y,
            'coverage_radius':  3,
            'label':            f'Ambulance {i + 1}',
        }
        for i, (x, y) in enumerate(state.placement)
    ]


def risk_map_to_dict():
    """
    WHAT THIS DOES:
    Returns the per-cell risk map the frontend uses to paint the heatmap.

    TWO DATA SOURCES:
    a) If Challenge 5 has run, state.cell_risk_map holds a value 0-100
       for every cell, derived from the predicted risk label of whichever
       named location sits there (or a nearby default for empty cells).
    b) If Challenge 5 has NOT run yet, fall back to simple rule-based values
       so the toggle is never completely blank.

    WHAT THE FRONTEND GETS:
      { "3,7": 75, "0,0": 25, ... }   ← key "x,y", value 0-100
    """
    # Priority: use ML-derived map if available
    if state.cell_risk_map:
        return state.cell_risk_map

    # Fallback: rule-based defaults (same logic as original app.py)
    risk_map = {}
    if state.grid:
        label_to_value = {'High': 75, 'Medium': 50, 'Low': 25}
        type_to_value  = {
            'industrial':      75,
            'power_plant':     50,
            'residential':     25,
            'hospital':        20,
            'ambulance_depot': 20,
            'school':          35,
        }
        for x in range(state.grid.size):
            for y in range(state.grid.size):
                ct = state.grid.grid[x][y]
                if ct:
                    base = ct.rsplit('_', 1)[0] if '_' in ct else ct
                    val  = type_to_value.get(base, 40)
                else:
                    val  = 40
                risk_map[f"{x},{y}"] = val

    return risk_map


def _build_cell_risk_map(predictor, location_risk: dict) -> dict:
    """
    WHAT THIS DOES:
    After Challenge 5 runs we know the risk label for each of the 6 named
    locations.  We extend that to every cell:
      • Named location cell  → use that location's predicted label
      • Empty cell           → average the labels of its nearest named locations
        (simple approach: find the closest named location by Euclidean distance
        and inherit its risk value)

    WHY WE DO THIS:
    The heatmap must colour all 100 cells, not just the 6 with buildings.
    This gives the map a realistic "danger gradient" radiating out from
    high-risk zones.

    RETURNS:
      dict  "x,y" → integer 0-100
    """
    import math

    label_to_value = {'Low': 20, 'Medium': 50, 'High': 80}

    # Build lookup: (x,y) → risk_value  for named locations
    named = {}
    for loc_name, (lx, ly) in state.grid.locations.items():
        label = location_risk.get(loc_name, 'Low')
        named[(lx, ly)] = label_to_value[label]

    cell_map = {}
    for x in range(state.grid.size):
        for y in range(state.grid.size):
            ct = state.grid.grid[x][y]
            if ct:
                # Named location cell – use its own risk
                label = location_risk.get(ct, 'Low')
                cell_map[f"{x},{y}"] = label_to_value[label]
            else:
                # Empty cell – inherit from closest named location
                best_dist = float('inf')
                best_val  = 40
                for (lx, ly), val in named.items():
                    d = math.sqrt((x - lx) ** 2 + (y - ly) ** 2)
                    if d < best_dist:
                        best_dist = d
                        best_val  = val
                cell_map[f"{x},{y}"] = best_val

    return cell_map


def civilians_to_dict():
    """
    WHAT THIS DOES:
    Returns the current list of unrescued civilians with their grid
    coordinates so the frontend can draw a person-icon on the canvas.

    WHAT THE FRONTEND GETS PER CIVILIAN:
      { location:'school', x:2, y:4, status:'waiting' }
    """
    if not state.simulation or not state.grid:
        return []

    result = []
    for location in state.simulation.civilians:
        pos = state.grid.locations.get(location)
        if pos:
            result.append({
                'location': location,
                'x':        pos[0],
                'y':        pos[1],
                'status':   'waiting',
            })
    return result


def events_to_list():
    """
    WHAT THIS DOES:
    Returns the events that happened in the CURRENT simulation step so the
    frontend can append them to the event-log panel.

    LIKE YOU'RE 5:
    After each "Next Step" click, we tell the frontend: "here is what just
    happened (flood, rescue, move, …)" so it can show it in the log.
    """
    if not state.simulation or state.step == 0:
        return []

    idx = state.step - 1
    if idx >= len(state.simulation.events):
        return []

    colour_map = {
        'flood':        '#FF6B6B',
        'rescue':       '#51CF66',
        'movement':     '#4A9EFF',
        'new_civilian': '#FFD700',
        'returning':    '#9B59B6',
        'error':        '#FF3333',
    }

    return [
        {
            'type':    ev.get('type'),
            'message': ev.get('message'),
            'color':   colour_map.get(ev.get('type', ''), '#888888'),
        }
        for ev in state.simulation.events[idx].get('events', [])
    ]


# ══════════════════════════════════════════════════════════════════
# FULL PAYLOAD HELPER
# ══════════════════════════════════════════════════════════════════

def _full_payload(extra: dict = None) -> dict:
    """
    WHAT THIS DOES:
    Build the complete JSON payload that every endpoint sends back.
    Having one function avoids copy-paste between /api/init, /api/step,
    /api/reset, and /api/state.

    WHAT IT CONTAINS:
      grid          ← Challenge 1 layout
      roads         ← Challenge 2 MST (or Ch5 adjusted costs)
      ambulances    ← Challenge 3 GA placement
      risks         ← Challenge 5 heatmap (or fallback)
      civilians     ← Challenge 4 unrescued people
      events        ← Challenge 4 current-step events
      team_position ← Challenge 4 current location of the team
      step / total_steps / civilians_rescued / civilians_remaining
      stats         ← algorithm diagnostics for all challenges
    """
    if state.simulation and state.step > 0:
        sd = state.simulation.events[state.step - 1] \
             if state.step - 1 < len(state.simulation.events) else None
        team_pos  = sd['team_position'] if sd else state.simulation.team_position
        rescued   = sd['civilians_rescued'] if sd else len(state.simulation.rescued_civilians)
        remaining = sd['civilians_remaining'] if sd else len(state.simulation.civilians)
    else:
        team_pos  = 'ambulance_depot'
        rescued   = 0
        remaining = len(state.simulation.civilians) if state.simulation else 0

    blocked = (len(state.simulation.router.blocked_roads) // 2
               if state.simulation else 0)

    payload = {
        'success':             True,
        'grid':                grid_to_dict(),
        'roads':               roads_to_dict(),
        'ambulances':          ambulances_to_dict(),
        'risks':               risk_map_to_dict(),
        'civilians':           civilians_to_dict(),
        'events':              events_to_list(),
        'step':                state.step,
        'total_steps':         20,
        'team_position':       team_pos,
        'civilians_rescued':   rescued,
        'civilians_remaining': remaining,
        'blocked_road_count':  blocked,

        # ── Challenge 3 summary ──────────────────────────────────
        'ch3_coverage_pct':   round(state.coverage_pct, 1),
        'ch3_coverage_count': state.coverage_count,
        'ch3_num_ambulances': len(state.placement),

        # ── Challenge 5 summary ──────────────────────────────────
        'ch5_location_risk':  state.location_risk,   # name → label
        'ch5_trained':        state.predictor is not None,

        # ── Stats for all challenges ─────────────────────────────
        'stats': {
            'challenge1': state.stats1,
            'challenge2': state.stats2,
            'challenge3': {
                k: v for k, v in state.stats3.items()
                if k != 'best_fitness_history'   # too long for JSON
            },
            'challenge5': {
                'original_total_cost': state.stats5.get('original_total_cost', 0),
                'adjusted_total_cost': state.stats5.get('adjusted_total_cost', 0),
                'risk_multiplier_map': state.stats5.get('risk_multiplier_map', {}),
                'is_trained':          state.stats5.get('is_trained', False),
            },
            'challenge4': {
                'nodes_explored_astar': (
                    state.simulation.router.nodes_explored
                    if state.simulation else 0
                ),
            },
        },
    }

    if extra:
        payload.update(extra)

    return payload


# ══════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ══════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Serve the HTML page."""
    return render_template('index.html')


# ── /api/init ─────────────────────────────────────────────────────

@app.route('/api/init', methods=['POST'])
def init_simulation():
    """
    WHAT THIS DOES:
    Runs ALL five challenges in dependency order and stores the results in
    the global state object.  The frontend calls this once when the user
    clicks "Initialize".

    PIPELINE:
      Ch1 CSP  → grid (6 locations placed)
      Ch2 UCS  → mst  (minimum spanning tree)
      Ch3 GA   → placement, coverage stats
      Ch5 ML   → predictor, adjusted_network, cell_risk_map
      Ch4 A*   → simulation object (ready to step)

    WHY Ch5 BEFORE Ch4:
    Challenge 5 produces a risk-adjusted road network.  Challenge 4's A*
    router must use that adjusted network so it routes around dangerous areas.
    If we used the plain MST for A*, the risk multipliers would have no effect.

    LIKE YOU'RE 5:
    Set everything up in order so each challenge has what it needs from
    the ones before it.
    """
    try:
        state.reset()

        # ── Challenge 1: City Layout (CSP) ───────────────────────
        success1, grid, stats1 = solve_city_layout()
        if not success1:
            return jsonify({'success': False,
                            'error': 'Challenge 1 (CSP) failed to place all locations'}), 400

        if not all(verify_constraints(grid).values()):
            return jsonify({'success': False,
                            'error': 'Challenge 1 constraints not fully satisfied'}), 400

        state.grid   = grid
        state.stats1 = stats1

        # ── Challenge 2: Road Network (UCS / Dijkstra) ────────────
        mst, _total_cost, _redundancy, stats2 = solve_road_network(grid)
        state.mst    = mst
        state.stats2 = stats2

        # ── Challenge 3: Ambulance Placement (Genetic Algorithm) ──
        #
        # solve_ambulance_placement returns:
        #   (best_placement, coverage_count, coverage_pct, stats)
        # where best_placement is a list of (x, y) tuples.
        #
        placement, coverage_count, coverage_pct, stats3 = \
            solve_ambulance_placement(grid)

        state.placement      = placement        # [(x,y), (x,y), (x,y)]
        state.coverage_count = coverage_count   # int, e.g. 76
        state.coverage_pct   = coverage_pct     # float, e.g. 76.0
        state.stats3         = stats3

        # ── Challenge 5: Crime Prediction (KMeans + RandomForest) ─
        #
        # solve_crime_prediction returns:
        #   (predictor, adjusted_network, stats)
        #
        # predictor.apply_risk_to_network() already built location_risk
        # inside challenge5_crime but didn't expose it directly.
        # We re-derive it here from the adjusted edge costs vs base costs
        # so we can pass it to the frontend for the legend.
        #
        predictor, adjusted_network, stats5 = \
            solve_crime_prediction(grid, mst)

        state.predictor        = predictor
        state.adjusted_network = adjusted_network
        state.stats5           = stats5

        # Derive location_risk from the multiplier comparison
        # (adjusted_cost / base_cost) → multiplier → label
        mult_to_label = {v: k for k, v in predictor.risk_multiplier_map.items()}
        location_risk = {}
        for loc in grid.locations:
            # Take one representative edge touching this location
            neighbours = mst.adjacency_list.get(loc, [])
            if neighbours:
                neighbour, base = neighbours[0]
                adj  = adjusted_network.edges.get((loc, neighbour), base)
                mult = round(adj / base, 4) if base else 1.0
                # Round to nearest known multiplier
                closest = min(predictor.risk_multiplier_map.values(),
                              key=lambda m: abs(m - mult))
                label = mult_to_label.get(closest, 'Low')
            else:
                label = 'Low'
            location_risk[loc] = label

        state.location_risk = location_risk
        state.cell_risk_map = _build_cell_risk_map(predictor, location_risk)

        # ── Challenge 4: Emergency Routing (A*) ───────────────────
        #
        # IMPORTANT: pass adjusted_network (Ch5 output) so A* uses
        # risk-adjusted costs, not the plain MST.
        #
        simulation, events = solve_emergency_routing(grid, adjusted_network)
        state.simulation         = simulation
        state.all_events         = events
        state.step               = 0
        state.simulation.current_step = 0

        state.is_solved = True

        return jsonify(_full_payload({
            'constraints_verified': True,
            'ch1_status': f"CSP placed {stats1.get('locations_placed', 6)}/6 locations",
            'ch2_status': f"UCS MST cost={stats2.get('total_cost', 0):.1f} roads={stats2.get('roads_in_network', 0)}",
            'ch3_status': f"GA placed {len(placement)} ambulances covering {coverage_pct:.1f}% of grid",
            'ch5_status': f"ML trained — adjusted network cost={stats5.get('adjusted_total_cost', 0):.2f}",
            'ch4_status': "A* router ready — 20 steps available",
        }))

    except Exception as e:
        import traceback
        return jsonify({'success': False, 'error': str(e),
                        'trace': traceback.format_exc()}), 500


# ── /api/step ─────────────────────────────────────────────────────

@app.route('/api/step', methods=['POST'])
def next_step():
    """
    WHAT THIS DOES:
    Advances the Challenge 4 A* simulation by one step and returns the
    updated full state so the frontend can redraw everything.

    WHY WE RETURN THE FULL PAYLOAD:
    After a step, roads can be blocked (flood) and civilians can change.
    Sending the complete state every time means the frontend never gets
    out of sync — it just replaces its local copy.
    """
    if not state.is_solved or not state.simulation:
        return jsonify({'success': False,
                        'error': 'Simulation not initialised — call /api/init first'}), 400

    if state.step >= 20:
        return jsonify({'success': False,
                        'error': 'Simulation already completed all 20 steps'}), 400

    step_result  = state.simulation.simulate_step()
    state.step   = step_result['step']

    return jsonify(_full_payload({'completed': state.step >= 20}))


# ── /api/reset ────────────────────────────────────────────────────

@app.route('/api/reset', methods=['POST'])
def reset():
    """
    WHAT THIS DOES:
    Resets ONLY the Challenge 4 simulation back to step 0 without
    re-running Challenges 1–3 and 5.

    WHY NOT RE-RUN EVERYTHING:
    Challenges 1–5 are deterministic (or seeded), so re-running them
    every reset would be slow.  The road layout, ambulance placement, and
    risk map stay the same; only the step counter and A* router reset.

    LIKE YOU'RE 5:
    Keep the city map the same, just put the ambulance team back at the
    depot and clear all the flood markers.
    """
    if not state.is_solved or not state.grid or not state.adjusted_network:
        return jsonify({'success': False,
                        'error': 'Simulation not initialised — call /api/init first'}), 400

    simulation, _ = solve_emergency_routing(state.grid, state.adjusted_network)
    state.simulation              = simulation
    state.step                    = 0
    state.simulation.current_step = 0
    state.all_events              = []

    return jsonify(_full_payload({'reset': True}))


# ── /api/state ────────────────────────────────────────────────────

@app.route('/api/state', methods=['GET'])
def get_state():
    """
    WHAT THIS DOES:
    Returns the complete current state.  Useful for page refresh — the
    frontend calls this on load to restore whatever it had before.
    """
    if not state.is_solved:
        return jsonify({'success': False,
                        'error': 'Simulation not initialised'}), 400

    return jsonify(_full_payload())


# ── /api/stats ────────────────────────────────────────────────────

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """
    WHAT THIS DOES:
    Returns detailed algorithm statistics for all five challenges.
    The frontend shows these in the stats panel.
    """
    if not state.is_solved:
        return jsonify({'success': False}), 400

    return jsonify({
        'success': True,

        # ── Challenge 1 ──────────────────────────────────────────
        'challenge1_csp': {
            'algorithm':           'Constraint Satisfaction Problem + Backtracking',
            'constraints_checked': state.stats1.get('constraints_checked', 0),
            'backtracks':          state.stats1.get('backtracks', 0),
            'locations_placed':    state.stats1.get('locations_placed', 0),
        },

        # ── Challenge 2 ──────────────────────────────────────────
        'challenge2_ucs': {
            'algorithm':      'Uniform Cost Search (Prim\'s MST)',
            'total_roads':    state.stats2.get('roads_in_network', 0),
            'total_cost':     state.stats2.get('total_cost', 0),
            'has_redundancy': state.stats2.get('has_redundancy', False),
            'nodes_explored': state.stats2.get('nodes_explored', 0),
        },

        # ── Challenge 3 ──────────────────────────────────────────
        'challenge3_ga': {
            'algorithm':       'Genetic Algorithm (coverage maximisation)',
            'num_ambulances':  state.stats3.get('num_ambulances', 3),
            'coverage_radius': state.stats3.get('coverage_radius', 3.0),
            'pop_size':        state.stats3.get('pop_size', 20),
            'generations':     state.stats3.get('generations', 50),
            'mutation_rate':   state.stats3.get('mutation_rate', 0.1),
            'cells_covered':   state.stats3.get('cells_covered', 0),
            'total_cells':     state.stats3.get('total_cells', 100),
            'coverage_pct':    state.stats3.get('coverage_pct', 0.0),
            'placements':      state.placement,
        },

        # ── Challenge 5 ──────────────────────────────────────────
        'challenge5_crime': {
            'algorithm':             'KMeans Clustering + Random Forest Classifier',
            'is_trained':            state.stats5.get('is_trained', False),
            'original_total_cost':   state.stats5.get('original_total_cost', 0),
            'adjusted_total_cost':   state.stats5.get('adjusted_total_cost', 0),
            'risk_multiplier_map':   state.stats5.get('risk_multiplier_map', {}),
            'location_risk':         state.location_risk,
        },

        # ── Challenge 4 ──────────────────────────────────────────
        'challenge4_astar': {
            'algorithm':            'A* Search with dynamic obstacle handling',
            'current_step':         state.step,
            'team_position':        (state.simulation.team_position
                                     if state.simulation else 'ambulance_depot'),
            'civilians_rescued':    (len(state.simulation.rescued_civilians)
                                     if state.simulation else 0),
            'nodes_explored_astar': (state.simulation.router.nodes_explored
                                     if state.simulation else 0),
            'blocked_roads':        (len(state.simulation.router.blocked_roads) // 2
                                     if state.simulation else 0),
        },
    })


# ── /api/toggle-overlay ───────────────────────────────────────────

@app.route('/api/toggle-overlay', methods=['POST'])
def toggle_overlay():
    """
    Acknowledge overlay toggle from frontend.
    The frontend manages its own toggle state; we just confirm receipt.
    """
    overlay = (request.json or {}).get('overlay', '')
    return jsonify({'success': True, 'overlay': overlay})


# ══════════════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  CityMind — All 5 Challenges")
    print("=" * 60)
    print("  Ch1  CSP          city layout")
    print("  Ch2  UCS          road network (MST)")
    print("  Ch3  Genetic Algo ambulance placement")
    print("  Ch5  KMeans+RF    crime risk → road cost multipliers")
    print("  Ch4  A*           emergency routing on risk-adjusted map")
    print("=" * 60)
    print("\n  Open: http://localhost:5000")
    print("  Stop: Ctrl+C\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
