#pragma once
#include <iostream>
#include "data.hpp"
#include "solver.hpp"
#include "heuristics.hpp"
#include "reducer.hpp"



class BendersSolver {
private:
	const Instance& ins;
	IloEnv env;
	double relative_gap;  // Relative gap tolerance for convergence
	int max_iterations;   // Maximum number of Benders iterations

public:
	BendersSolver(const Instance& instance, double gap = 0.001, int max_iter = 100) : ins(instance), relative_gap(gap), max_iterations(max_iter) {}
	~BendersSolver() { env.end(); cout << "end delete!!!" << endl; }

	SolutionResult solve_benders() {
		SolutionResult result;
		result.scenario_id = -1;
		result.solution_found = false;
		result.objective_value = std::numeric_limits<double>::infinity(); // Initialize to infinity
		result.x_solution.assign(ins.num_facilities, false);

		try {
			// --- 1. Master Problem ---
			IloModel master_model(env);
			IloNumVarArray x(env, ins.num_facilities, 0, 1, ILOBOOL); // Facility opening
			IloNumVar theta(env, -IloInfinity, IloInfinity, ILOFLOAT, "theta"); // Lower bound on second-stage cost

			// Objective: Minimize first-stage cost + lower bound on second-stage cost
			IloExpr master_objective(env);
			for (int j = 0; j < ins.num_facilities; ++j) {
				master_objective += ins.open_costs[j] * x[j];
			}
			master_objective += theta;
			master_model.add(IloMinimize(env, master_objective));
			master_objective.end();

			IloCplex master_cplex(master_model);
			master_cplex.setOut(env.getNullStream());
			master_cplex.setParam(IloCplex::Param::TimeLimit, 60.0);

			// --- 2. Benders Iterations ---
			double lower_bound = -IloInfinity;
			double upper_bound = std::numeric_limits<double>::infinity();
			std::vector<bool> best_x_solution(ins.num_facilities, false);

			for (int iteration = 0; iteration < max_iterations; ++iteration) {
				std::cout << "Benders Iteration " << iteration + 1 << std::endl;

				// Solve the master problem
				if (!master_cplex.solve()) {
					result.status_message = "Master problem infeasible/unsolved.";
					return result;
				}

				lower_bound = master_cplex.getObjValue();
				std::cout << "  Master Problem Objective: " << lower_bound << std::endl;

				// Get the master problem solution
				std::vector<bool> current_x_solution(ins.num_facilities);
				for (int j = 0; j < ins.num_facilities; ++j) {
					current_x_solution[j] = (master_cplex.getValue(x[j]) > 0.5);
				}

				// --- 3. Solve Subproblems (one for each scenario) ---
				double second_stage_cost_sum = 0.0;
				bool feasibility_cut_needed = false;

				for (const auto& scenario : ins.scenarios) {
					IloModel subproblem_model(env);

					// Second-stage variables (scenario-specific)
					IloNumVarArray y(env, ins.num_facilities * ins.num_clients, 0.0, IloInfinity);
					IloNumVarArray e(env, ins.num_clients, 0.0, IloInfinity);

					// Objective: Minimize second-stage costs for this scenario
					IloExpr subproblem_objective(env);
					for (int j = 0; j < ins.num_facilities; ++j) {
						for (int i = 0; i < ins.num_clients; ++i) {
							subproblem_objective += ins.transportation_cost[j][i] * y[j * ins.num_clients + i];
						}
					}
					for (int i = 0; i < ins.num_clients; ++i) {
						subproblem_objective += ins.shortage_penalty[i] * e[i];
					}
					subproblem_model.add(IloMinimize(env, subproblem_objective));
					subproblem_objective.end();

					// Constraints
					// Demand constraint
					for (int i = 0; i < ins.num_clients; ++i) {
						IloExpr demand_expr(env);
						for (int j = 0; j < ins.num_facilities; ++j) {
							demand_expr += y[j * ins.num_clients + i];
						}
						demand_expr += e[i];
						subproblem_model.add(demand_expr == scenario.demand[i]);
						demand_expr.end();
					}

					// Capacity constraint (linking to first-stage solution)
					for (int j = 0; j < ins.num_facilities; ++j) {
						IloExpr capacity_expr(env);
						for (int i = 0; i < ins.num_clients; ++i) {
							capacity_expr += y[j * ins.num_clients + i];
						}
						// FIX X VALUES BASED ON MASTER PROBLEM
						subproblem_model.add(capacity_expr <= ins.facility_capacity[j] * (current_x_solution[j] ? 1.0 : 0.0));
						capacity_expr.end();
					}

					IloCplex subproblem_cplex(subproblem_model);
					subproblem_cplex.setOut(env.getNullStream());
					subproblem_cplex.setParam(IloCplex::Param::TimeLimit, 30.0);

					if (!subproblem_cplex.solve()) {
						std::cout << "WARNING: Subproblem infeasible for scenario " << scenario.id << std::endl;
						feasibility_cut_needed = true;

						// --- Generate Feasibility Cut ---
						// We need to get the dual ray that proves infeasibility. CPLEX can provide this.
						IloRange demand_constraint;
						IloNumVarArray dual_vars(env, ins.num_clients);
						IloRangeArray dual_constraints(env);
						for (int i = 0; i < ins.num_clients; ++i) {
							IloExpr demand_expr(env);
							for (int j = 0; j < ins.num_facilities; ++j) {
								demand_expr += y[j * ins.num_clients + i];
							}
							demand_expr += e[i];
							demand_constraint = (demand_expr == scenario.demand[i]);
							dual_constraints.add(demand_constraint);
							demand_expr.end();
						}

						IloNumArray duals(env);
						subproblem_cplex.getDuals(duals, dual_constraints);
						// Create the feasibility cut
						IloExpr feasibility_cut_expr(env);
						for (int j = 0; j < ins.num_facilities; ++j) {
							double dual_capacity_sum = 0.0;
							for (int i = 0; i < ins.num_clients; ++i) {
								dual_capacity_sum += duals[i];
							}
							feasibility_cut_expr += (ins.facility_capacity[j] * x[j] * dual_capacity_sum);
						}
						IloNumExpr RHS = 0;
						for (int i = 0; i < ins.num_clients; i++) {
							RHS += scenario.demand[i] * duals[i];
						}
						master_model.add(RHS <= feasibility_cut_expr);
						feasibility_cut_expr.end();
						duals.end();

						// Clean up the demand constraint and dual constraint
						dual_constraints.end();

						break; // No need to solve other subproblems if one is infeasible
					}
					else {
						second_stage_cost_sum += subproblem_cplex.getObjValue();
					}
				}

				// --- 4. Add Optimality Cut (if all subproblems are feasible) ---
				if (!feasibility_cut_needed) {
					double average_second_stage_cost = second_stage_cost_sum / ins.scenarios.size();
					std::cout << "  Average Second Stage Cost: " << average_second_stage_cost << std::endl;
					upper_bound = std::min(upper_bound, CalculateTotalCost(ins, current_x_solution));

					// Optimality cut: theta >= average_second_stage_cost
					IloExpr optimality_cut_expr(env);
					optimality_cut_expr += theta;
					master_model.add(theta >= average_second_stage_cost);
					optimality_cut_expr.end();
				}
				else {
					std::cout << "  Feasibility cut added." << std::endl;
				}

				// --- 5. Check Convergence ---
				double gap = std::abs(upper_bound - lower_bound) / std::abs(upper_bound);
				std::cout << "  Gap: " << gap << std::endl;

				if (gap <= relative_gap) {
					std::cout << "Benders converged!" << std::endl;
					result.solution_found = true;
					result.objective_value = upper_bound;
					result.status_message = "Benders converged. Optimal solution found.";
					best_x_solution = current_x_solution;
					break;
				}
			}

			// --- Set the best solution found ---
			result.x_solution = best_x_solution;

		}
		catch (const IloException& e) {
			result.status_message = "CPLEX Exception (Benders): " + std::string(e.getMessage());
		}
		catch (...) {
			result.status_message = "An unknown error occurred (Benders).";
		}
		env.end();
		return result;
	}

	// A helper function to calculate the total cost
	double CalculateTotalCost(const Instance& ins, const std::vector<bool>& x_decision) {
		double total_cost = 0.0;
		for (int j = 0; j < ins.num_facilities; ++j) {
			if (x_decision[j]) {
				total_cost += ins.open_costs[j];
			}
		}

		// Solve the second-stage subproblem (min-cost flow)
		for (const auto& scenario : ins.scenarios) {
			IloModel model(env);
			IloNumVarArray y(env, ins.num_facilities * ins.num_clients, 0.0, IloInfinity); // y_ji
			IloNumVarArray e(env, ins.num_clients, 0.0, IloInfinity); // e_i

			IloExpr second_stage_cost(env);
			for (int j = 0; j < ins.num_facilities; ++j) {
				for (int i = 0; i < ins.num_clients; ++i) {
					second_stage_cost += ins.transportation_cost[j][i] * y[j * ins.num_clients + i];
				}
			}
			for (int i = 0; i < ins.num_clients; ++i) {
				second_stage_cost += ins.shortage_penalty[i] * e[i];
			}
			model.add(IloMinimize(env, second_stage_cost));
			second_stage_cost.end();

			// Demand constraint: sum_j(y_ji) + e_i = d_i
			for (int i = 0; i < ins.num_clients; ++i) {
				IloExpr demand_expr(env);
				for (int j = 0; j < ins.num_facilities; ++j) {
					demand_expr += y[j * ins.num_clients + i];
				}
				demand_expr += e[i];
				model.add(demand_expr == scenario.demand[i]);
				demand_expr.end();
			}

			// Capacity constraint: sum_i(y_ji) <= u_j * x_j
			for (int j = 0; j < ins.num_facilities; ++j) {
				IloExpr capacity_expr(env);
				for (int i = 0; i < ins.num_clients; ++i) {
					capacity_expr += y[j * ins.num_clients + i];
				}
				// If facility j is open, its capacity is available. If not, nothing can be shipped.
				model.add(capacity_expr <= (x_decision[j] ? ins.facility_capacity[j] : 0.0));
				capacity_expr.end();
			}

			IloCplex cplex(model);
			cplex.setOut(env.getNullStream()); // Suppress solver output

			if (cplex.solve()) {
				total_cost += cplex.getObjValue();
			}
		}
		return total_cost / ins.scenarios.size();
	}
};