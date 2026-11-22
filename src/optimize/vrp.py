"""OR-Tools Vehicle Routing Problem, dibandingkan dengan greedy nearest neighbor.

Dipakai untuk contoh penjadwalan kru/venue. Matriks jarak (n x n) diberikan
oleh caller; implementasi ini tidak mengasumsikan geografi.
"""

from __future__ import annotations

from ortools.constraint_solver import pywrapcp, routing_enums_pb2


def solve_vrp(distance_matrix, num_vehicles=1, depot=0):
    n = len(distance_matrix)
    manager = pywrapcp.RoutingIndexManager(n, num_vehicles, depot)
    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node = manager.IndexToNode(to_index)
        return int(distance_matrix[from_node][to_node])

    transit_callback_index = routing.RegisterTransitCallback(distance_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    search_parameters = pywrapcp.DefaultRoutingSearchParameters()
    search_parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    )
    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    search_parameters.time_limit.seconds = 10

    solution = routing.SolveWithParameters(search_parameters)
    if solution is None:
        raise RuntimeError("VRP tidak menemukan solusi")

    routes = []
    for vehicle_id in range(num_vehicles):
        index = routing.Start(vehicle_id)
        route = []
        while not routing.IsEnd(index):
            route.append(manager.IndexToNode(index))
            index = solution.Value(routing.NextVar(index))
        route.append(manager.IndexToNode(index))
        routes.append(route)

    total_distance = solution.ObjectiveValue()
    return {"routes": routes, "total_distance": total_distance}


def greedy_vrp(distance_matrix, depot=0):
    """Nearest neighbor dari depot, satu kendaraan."""
    n = len(distance_matrix)
    visited = {depot}
    route = [depot]
    current = depot
    total = 0
    while len(visited) < n:
        candidates = [j for j in range(n) if j not in visited]
        next_node = min(candidates, key=lambda j: distance_matrix[current][j])
        total += distance_matrix[current][next_node]
        visited.add(next_node)
        route.append(next_node)
        current = next_node
    total += distance_matrix[current][depot]
    route.append(depot)
    return {"routes": [route], "total_distance": total}
