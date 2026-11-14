"""Independent whole-solution parcel replay, independent of search/repair code."""
from collections import Counter,defaultdict
from math import ceil,hypot,isfinite
from model_options import rules


def validate(instance,solution):
    options=rules(instance);nodes=instance.node_by_id
    customers={n.id:n for n in instance.customers};sats={n.id:n for n in instance.satellites}
    cps={n.id for n in instance.collaboration_points};depots={n.id:n for n in instance.depots}
    vehicles={v.id:v for v in instance.second_echelon_vehicles};first_vehicles={v.id:v for v in instance.first_echelon_vehicles}
    errors=[];served=Counter();outgoing=defaultdict(list);incoming=defaultdict(list)
    sat_load=Counter();sat_routes=Counter();cp_routes=defaultdict(list);actual_assignments={}
    used_vehicles=set();second_distance=0.;second_fixed=0.
    def fail(message):errors.append(message)
    def distance(path):
        return sum(hypot(nodes[a].x-nodes[b].x,nodes[a].y-nodes[b].y) for a,b in zip(path,path[1:]))
    if set(solution.assignments)!=set(customers):fail('Assignment coverage')
    for route in solution.second_echelon_routes:
        v=vehicles.get(route.vehicle_id);sat=sats.get(route.satellite_id)
        if v is None or sat is None:
            fail('Unknown second vehicle or satellite');continue
        if v.lsp!=route.lsp or sat.lsp!=route.lsp:fail('Second vehicle/satellite owner')
        if route.vehicle_id in used_vehicles:fail('Second physical vehicle reused')
        used_vehicles.add(route.vehicle_id);sat_routes[sat.id]+=1;second_fixed+=v.fixed_cost
        own=list(route.core_customers);receipt=list(route.non_core_customers);export=list(route.outbound_customers)
        if not own and not receipt and not export:fail('Empty route counted as active')
        if len(set(own+receipt+export))!=len(own+receipt+export):fail('Repeated/overlapping parcel tasks')
        if any(c not in customers for c in own+receipt+export):fail('Unknown customer task');continue
        if any(customers[c].lsp!=route.lsp for c in own+export):fail('Owned parcel on wrong company')
        if any(customers[c].lsp==route.lsp for c in receipt):fail('Own parcel marked as foreign receipt')
        path=list(route.path);cp=route.collaboration_point_id
        if len(path)<2 or path[0]!=sat.id or path[-1]!=sat.id:fail('Second route not closed')
        if any(n not in nodes for n in path):fail('Unknown route node');continue
        if cp is not None and cp not in cps:fail('Unknown CP')
        if Counter(path[1:-1])!=Counter(own+receipt+([cp] if cp else [])):fail('Route/task visit mismatch')
        if bool(export or receipt)!=bool(cp):fail('CP visit and transfer tasks differ')
        if cp:
            cp_routes[cp].append(route)
            if path.count(cp)!=1:fail('CP visit count')
        load=set(own+export);initial=sum(customers[c].demand for c in load);sat_load[sat.id]+=initial
        if initial!=route.pre_cp_load:fail('Stored initial load')
        def load_check():
            if not 0<=sum(customers[c].demand for c in load)<=v.capacity:fail('Parcel capacity')
        load_check();visited_cp=False;cp_load=0
        for node in path[1:-1]:
            if node==cp:
                for cid in export:
                    if cid not in load:fail('Parcel was not carried to CP')
                    else:load.remove(cid)
                    outgoing[cid].append((cp,route.vehicle_id,sat.id,route.lsp))
                load_check()
                for cid in receipt:
                    if cid in load:fail('Receipt already carried')
                    load.add(cid);incoming[cid].append((cp,route.vehicle_id,sat.id,route.lsp))
                cp_load=sum(customers[c].demand for c in load);load_check();visited_cp=True
            elif node in customers:
                served[node]+=1
                if node in receipt and not visited_cp:fail('Foreign delivery before CP')
                if node in own and visited_cp and options.own_delivery_before_cp:fail('Own delivery after CP under prefix rule')
                if node not in load:fail('Delivery without carried parcel')
                else:load.remove(node)
                load_check()
                actual_assignments[node]=(sat.id,cp if node in receipt else None,route.lsp)
        if load:fail('Return with parcels')
        if cp_load!=route.post_cp_load:fail('Stored CP load')
        length=distance(path);second_distance+=length
        if not isfinite(route.distance) or abs(length-route.distance)>1e-6:fail('Second distance mismatch')
    if set(served)!=set(customers) or any(n!=1 for n in served.values()):fail('Unique customer service')
    for sat,load in sat_load.items():
        if load>sats[sat].capacity:fail('Satellite supply capacity')
    if options.enforce_satellite_vehicle_limit:
        for sat,count in sat_routes.items():
            if count>ceil(sats[sat].capacity/instance.second_vehicle_capacity):fail('Satellite route limit')
    for cp,routes in cp_routes.items():
        if options.max_vehicles_per_cp is not None and len(routes)>options.max_vehicles_per_cp:fail('CP vehicle bound')
        if len(routes)<2 or len({r.lsp for r in routes})<2:fail('CP exchange lacks different LSP vehicles')
    if set(outgoing)!=set(incoming):fail('Outbound/received parcel identity mismatch')
    for cid in outgoing.keys()|incoming.keys():
        if len(outgoing[cid])!=1 or len(incoming[cid])!=1:fail('Parcel donor/receiver multiplicity');continue
        donor=outgoing[cid][0];receiver=incoming[cid][0]
        if donor[0]!=receiver[0]:fail('Parcel collected from a different CP')
        if donor[3]!=customers[cid].lsp or donor[3]==receiver[3]:fail('Transfer company ownership')
        assignment=solution.assignments.get(cid)
        if assignment is None or (assignment.origin_satellite_id,assignment.clustered_satellite_id,assignment.collaboration_point_id)!=(donor[2],receiver[2],donor[0]):fail('Transfer assignment/physical flow')
    for cid,(sat,cp,lsp) in actual_assignments.items():
        assignment=solution.assignments.get(cid)
        if assignment is None:continue
        if cp is None and (assignment.origin_satellite_id!=sat or assignment.clustered_satellite_id!=sat or assignment.collaboration_point_id is not None):fail('Own assignment/route mismatch')
        if cp is not None and assignment.clustered_satellite_id!=sat:fail('Receiving satellite mismatch')
    first_distance=0.;first_fixed=0.;used_first=set();supplied=Counter()
    for route in solution.first_echelon_routes:
        vehicle=first_vehicles.get(route.vehicle_id);path=list(route.path)
        if vehicle is None:fail('Unknown first vehicle');continue
        if vehicle.lsp!=route.lsp or route.vehicle_id in used_first:fail('First vehicle owner/uniqueness')
        used_first.add(route.vehicle_id);first_fixed+=vehicle.fixed_cost
        if route.depot_id not in depots or depots[route.depot_id].lsp!=route.lsp:fail('First depot owner')
        if len(path)<2 or path[0]!=route.depot_id or path[-1]!=route.depot_id:fail('First route not closed')
        if any(n not in nodes for n in path):fail('Unknown first route node');continue
        if Counter(path[1:-1])!=Counter(route.satellite_ids) or len(set(route.satellite_ids))!=len(route.satellite_ids):fail('First satellite visits')
        if any(s not in sats or sats[s].lsp!=route.lsp for s in route.satellite_ids):fail('First satellite owner');continue
        load=sum(sat_load[s] for s in route.satellite_ids)
        if route.load!=load or load>vehicle.capacity:fail('First supply capacity or stored load')
        for sat in route.satellite_ids:supplied[sat]+=sat_load[sat]
        length=distance(path);first_distance+=length
        if abs(length-route.distance)>1e-6:fail('First distance mismatch')
    if +supplied!=+sat_load:fail('First/second supply conservation')
    total_distance=first_distance+second_distance;fixed=first_fixed+second_fixed
    if abs(solution.total_distance-total_distance)>1e-6:fail('Complete distance mismatch')
    if abs(solution.total_fixed_cost-fixed)>1e-6:fail('Complete fixed cost mismatch')
    if abs(solution.total_cost-total_distance-fixed)>1e-6:fail('Complete cost mismatch')
    return {'passed':not errors,'errors':errors,'supply':dict(sat_load),'first_distance':first_distance,
        'second_distance':second_distance,'fixed_cost':fixed,'parcel_replay':True,
        'model_options':options.to_dict(),'second_vehicles':len(used_vehicles),'used_cps':len(cp_routes)}

