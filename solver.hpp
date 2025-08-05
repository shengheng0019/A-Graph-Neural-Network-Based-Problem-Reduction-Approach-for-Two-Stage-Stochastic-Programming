#pragma once
#include <iostream>
#include <vector>
#include "data.hpp"
#include <ilcplex/ilocplex.h>

using namespace std;




struct SolutionResult {
	int scenario_id;
	bool solution_found;
	double objective_value;
	std::vector<bool> x_solution;
	std::string status_message;
	int replications = 0;
	double statistical_lower_bound = 0.0;
	double statistical_upper_bound = 0.0;
};

// --- 2. CPLEX Direct Solver Class ---
class CplexDirectSolver {
private:
	const Instance& ins;


public:
	CplexDirectSolver(const Instance& instance) : ins(instance) {}

	~CplexDirectSolver() {
	}


	/**
	 * @brief Solves the CFLP for a single given scenario using CPLEX.
	 * Implements the requested time limit and fallback strategy.
	 * @param scenario The specific scenario to solve for.
	 * @return A SolutionResult struct containing the outcome.
	 */
	SolutionResult solve_for_scenario(const Scenario& scenario) {
		SolutionResult result;
		result.scenario_id = scenario.id;
		result.solution_found = false;
		result.objective_value = -1.0;
		result.x_solution.assign(ins.num_facilities, false);
		IloEnv env;
		IloModel model(env);
		try {
			// --- Define Variables ---
			IloNumVarArray x(env, ins.num_facilities, 0, 1, ILOBOOL); // x_j
			IloNumVarArray y(env, ins.num_facilities * ins.num_clients, 0.0, IloInfinity); // y_ji
			IloNumVarArray e(env, ins.num_clients, 0.0, IloInfinity); // e_i

			// --- Define Objective Function ---
			IloExpr objective(env);
			// 1. First-stage opening costs
			for (int j = 0; j < ins.num_facilities; ++j) {
				objective += ins.open_costs[j] * x[j];
			}
			// 2. Second-stage transportation and penalty costs
			for (int j = 0; j < ins.num_facilities; ++j) {
				for (int i = 0; i < ins.num_clients; ++i) {
					objective += ins.transportation_cost[j][i] * y[j * ins.num_clients + i];
				}
			}
			for (int i = 0; i < ins.num_clients; ++i) {
				objective += ins.shortage_penalty[i] * e[i];
			}
			model.add(IloMinimize(env, objective));
			objective.end();

			// --- Define Constraints ---
			// Demand constraint: sum_j(y_ji) + e_i = d_is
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
				model.add(capacity_expr <= ins.facility_capacity[j] * x[j]);
				capacity_expr.end();
			}

			// --- Solve with CPLEX (Attempt 1) ---
			IloCplex cplex(model);
			cplex.setOut(env.getNullStream()); // Suppress solver output
			cplex.setParam(IloCplex::Param::TimeLimit, 5.0); // 5-second time limit

			std::cout << "Solving for scenario " << scenario.id << " (5s time limit)..." << std::endl;
			cplex.solve();

			// --- Check for Solution and Handle Fallback ---
			if (cplex.isPrimalFeasible()) {
				//result.status_message = "Solution found within 5s time limit. Status: " + std::string(cplex.getStatus().toString());
				result.solution_found = true;
			}
			else {
				std::cout << "  -> No feasible solution found in 5s. Retrying to find first feasible..." << std::endl;
				result.status_message = "No feasible solution in 5s. ";

				// Fallback: Reset and solve for the first feasible solution
				cplex.setParam(IloCplex::Param::MIP::Limits::Solutions, 1); // Stop after 1st feasible
				cplex.setParam(IloCplex::Param::TimeLimit, 60.0); // New generous time limit

				cplex.solve();

				if (cplex.isPrimalFeasible()) {
					//result.status_message += "Found first feasible solution. Status: " + std::string(cplex.getStatus().toString());
					result.solution_found = true;
				}
				else {
					//result.status_message += "Failed to find any feasible solution. Status: " + std::string(cplex.getStatus().toString());
					result.solution_found = false;
				}
			}

			// --- Extract Solution if Found ---
			if (result.solution_found) {
				result.objective_value = cplex.getObjValue();
				for (int j = 0; j < ins.num_facilities; ++j) {
					// Use a tolerance for floating point comparisons
					if (cplex.getValue(x[j]) > 0.9) {
						result.x_solution[j] = true;
					}
				}
			}

		}
		catch (const IloException& e) {
			result.status_message = "CPLEX Exception: " + std::string(e.getMessage());
		}
		catch (...) {
			result.status_message = "An unknown error occurred.";
		}
		model.end();
		env.end();
		return result;
	}

	// =========================================================================
	// === NEW FUNCTION: SOLVE THE REDUCED MODEL ===
	// =========================================================================
	/**
	 * @brief Solves a reduced version of the two-stage model.
	 * @param fixed_x_decisions A vector specifying which x_j are fixed.
	 * Use 1 for fixed open, 0 for fixed closed, -1 for free.
	 * @param scenario_subset A vector containing only the scenarios to include in the model.
	 * @return A SolutionResult struct with the outcome of the reduced problem.
	 */
	SolutionResult solve_reduced_model(
		const std::vector<int>& fixed_x_decisions,
		const std::vector<Scenario>& scenario_subset,
		const std::vector<double>& p
	) {
		IloEnv env;
		SolutionResult result;
		result.scenario_id = -1; // Indicates a multi-scenario run
		result.solution_found = false;
		result.objective_value = -1.0;
		result.x_solution.assign(ins.num_facilities, false);

		if (scenario_subset.empty()) {
			result.status_message = "Error: Scenario subset cannot be empty.";
			return result;
		}

		IloModel model(env);
		try {
			// --- Define Variables ---
			// First-stage variables (x_j) are always present
			IloNumVarArray x(env, ins.num_facilities, 0, 1, ILOBOOL);

			// Second-stage variables (y_jis, e_is) depend on the scenario subset
			const int num_reduced_scenarios = scenario_subset.size();
			IloNumVarArray y(env, ins.num_facilities * ins.num_clients * num_reduced_scenarios, 0.0, IloInfinity);
			IloNumVarArray e(env, ins.num_clients * num_reduced_scenarios, 0.0, IloInfinity);

			// --- Define Objective Function ---
			IloExpr objective(env);
			// 1. First-stage opening costs
			for (int j = 0; j < ins.num_facilities; ++j) {
				objective += ins.open_costs[j] * x[j];
			}

			// 2. Second-stage costs, averaged over the scenario subset
			IloExpr second_stage_costs(env);
			for (int s = 0; s < num_reduced_scenarios; ++s) {
				for (int j = 0; j < ins.num_facilities; ++j) {
					for (int i = 0; i < ins.num_clients; ++i) {
						// Index for y_jis: s * (J*I) + j*I + i
						int y_idx = s * (ins.num_facilities * ins.num_clients) + j * ins.num_clients + i;
						second_stage_costs += ins.transportation_cost[j][i] * y[y_idx] * p[s];
					}
				}
				for (int i = 0; i < ins.num_clients; ++i) {
					// Index for e_is: s*I + i
					int e_idx = s * ins.num_clients + i;
					second_stage_costs += ins.shortage_penalty[i] * e[e_idx] * p[s];
				}
			}
			objective += second_stage_costs;
			model.add(IloMinimize(env, objective));
			objective.end();
			second_stage_costs.end();

			// --- Define Constraints ---

			// ** NEW: Add constraints for fixed x variables **
			for (int j = 0; j < ins.num_facilities; ++j) {
				if (fixed_x_decisions[j] == 1) {
					model.add(x[j] == 1);
				}
				else if (fixed_x_decisions[j] == 0) {
					model.add(x[j] == 0);
				}
				// If -1, the variable remains free
			}

			// Second-stage constraints for each scenario in the subset
			for (int s = 0; s < num_reduced_scenarios; ++s) {
				const auto& current_scenario = scenario_subset[s];

				// Demand constraint: sum_j(y_jis) + e_is = d_is
				for (int i = 0; i < ins.num_clients; ++i) {
					IloExpr demand_expr(env);
					for (int j = 0; j < ins.num_facilities; ++j) {
						int y_idx = s * (ins.num_facilities * ins.num_clients) + j * ins.num_clients + i;
						demand_expr += y[y_idx];
					}
					int e_idx = s * ins.num_clients + i;
					demand_expr += e[e_idx];
					model.add(demand_expr == current_scenario.demand[i]);
					demand_expr.end();
				}

				// Capacity constraint: sum_i(y_jis) <= u_j * x_j
				for (int j = 0; j < ins.num_facilities; ++j) {
					IloExpr capacity_expr(env);
					for (int i = 0; i < ins.num_clients; ++i) {
						int y_idx = s * (ins.num_facilities * ins.num_clients) + j * ins.num_clients + i;
						capacity_expr += y[y_idx];
					}
					model.add(capacity_expr <= ins.facility_capacity[j] * x[j]);
					capacity_expr.end();
				}
			}

			// --- Solve with CPLEX ---
			IloCplex cplex(model);
			cplex.setOut(env.getNullStream());
			cplex.setParam(IloCplex::Param::TimeLimit, 30.0); // 30s time limit for the reduced problem

			cplex.solve();

			// --- Extract Solution ---
			if (cplex.isPrimalFeasible()) {
				result.solution_found = true;
				result.objective_value = cplex.getObjValue();
				result.status_message = "Optimal solution found. Status: ";

				for (int j = 0; j < ins.num_facilities; ++j) {
					if (cplex.getValue(x[j]) > 0.9) {
						result.x_solution[j] = true;
					}
				}
			}
			else {
				result.status_message = "No feasible solution found. Status: ";
			}

		}
		catch (const IloException& e) {
			result.status_message = "CPLEX Exception: " + std::string(e.getMessage());
		}
		catch (...) {
			result.status_message = "An unknown error occurred.";
		}
		env.end();
		return result;
	}

	SolutionResult solve_direct_cplex() {
		SolutionResult result;
		result.scenario_id = -1; // Multi-scenario
		result.solution_found = false;
		result.objective_value = -1.0;
		result.x_solution.assign(ins.num_facilities, false);
		IloEnv env;
		IloModel model(env);
		try {
			// --- First-Stage Variables ---
			IloNumVarArray x(env, ins.num_facilities, 0, 1, ILOBOOL); // Facility opening

			// --- Second-Stage Variables ---
			// Dimensions: Scenario, Facility, Client
			// y[s][j][i] is the flow from facility j to client i in scenario s
			// e[s][i] is the shortage at client i in scenario s
			std::vector<std::vector<std::vector<IloNumVar>>> y(ins.scenarios.size());
			std::vector<std::vector<IloNumVar>> e(ins.scenarios.size());

			for (size_t s = 0; s < ins.scenarios.size(); ++s) {
				y[s].resize(ins.num_facilities);
				for (int j = 0; j < ins.num_facilities; ++j) {
					y[s][j].resize(ins.num_clients);
					for (int i = 0; i < ins.num_clients; i++) {
						y[s][j][i] = IloNumVar(env, 0.0, IloInfinity, ILOFLOAT, ("y_" + std::to_string(s) + "_" + std::to_string(j) + "_" + std::to_string(i)).c_str());
					}
				}
				e[s].resize(ins.num_clients);
				for (int i = 0; i < ins.num_clients; i++) {
					e[s][i] = IloNumVar(env, 0.0, IloInfinity, ILOFLOAT, ("e_" + std::to_string(s) + "_" + std::to_string(i)).c_str());
				}
			}


			// --- Objective Function ---
			IloExpr objective(env);
			// First-stage costs
			for (int j = 0; j < ins.num_facilities; ++j) {
				objective += ins.open_costs[j] * x[j];
			}

			IloExpr sec_objective(env);
			// Second-stage costs (summed over all scenarios)
			for (size_t s = 0; s < ins.scenarios.size(); ++s) {
				for (int j = 0; j < ins.num_facilities; ++j) {
					for (int i = 0; i < ins.num_clients; ++i) {
						sec_objective += ins.transportation_cost[j][i] * y[s][j][i]; // Multiply by num scenarios to average
					}
				}
				for (int i = 0; i < ins.num_clients; ++i) {
					sec_objective += ins.shortage_penalty[i] * e[s][i];  // Multiply by num scenarios to average
				}
			}
			objective = objective + sec_objective/ins.scenarios.size();
			model.add(IloMinimize(env, objective));
			objective.end();

			// --- Constraints ---
			// Demand constraints (for each scenario)
			for (size_t s = 0; s < ins.scenarios.size(); ++s) {
				for (int i = 0; i < ins.num_clients; ++i) {
					IloExpr demand_expr(env);
					for (int j = 0; j < ins.num_facilities; ++j) {
						demand_expr += y[s][j][i];
					}
					demand_expr += e[s][i];
					model.add(demand_expr == ins.scenarios[s].demand[i]);
					demand_expr.end();
				}
			}

			// Capacity constraints (for each scenario)
			for (size_t s = 0; s < ins.scenarios.size(); ++s) {
				for (int j = 0; j < ins.num_facilities; ++j) {
					IloExpr capacity_expr(env);
					for (int i = 0; i < ins.num_clients; ++i) {
						capacity_expr += y[s][j][i];
					}
					model.add(capacity_expr <= ins.facility_capacity[j] * x[j]);
					capacity_expr.end();
				}
			}

			// --- Solve with CPLEX ---
			IloCplex cplex(model);
			//cplex.setOut(env.getNullStream());
			cplex.setParam(IloCplex::Param::TimeLimit, 60.0);

			
			cplex.exportModel("model.lp");
			cplex.solve();
			if (cplex.isPrimalFeasible()) {
				result.solution_found = true;
				result.objective_value = cplex.getObjValue();
				result.status_message = "Optimal solution found (Direct CPLEX). Status: ";

				for (int j = 0; j < ins.num_facilities; ++j) {
					if (cplex.getValue(x[j]) > 0.9) {
						result.x_solution[j] = true;
					}
				}
			}
			else {
				cout << "No feasible solution found (Direct CPLEX)" << endl;
				result.status_message = "No feasible solution found (Direct CPLEX). Status: ";
			}

		}
		catch (const IloException& e) {
			result.status_message = "CPLEX Exception (Direct CPLEX): " + std::string(e.getMessage());
		}
		catch (...) {
			result.status_message = "An unknown error occurred (Direct CPLEX).";
		}
		env.end();
		return result;
	}

};


double SolveQxs(vector<bool> x_sol,vector<int>demand,const Instance& master_instance, const IloEnv& env)
{
	IloModel sub_model(env);
	IloNumVarArray y(env, master_instance.num_facilities * master_instance.num_clients, 0.0, IloInfinity);
	IloNumVarArray e(env, master_instance.num_clients, 0.0, IloInfinity);

	IloExpr sub_obj(env);
	for (int j = 0; j < master_instance.num_facilities; ++j) for (int i = 0; i < master_instance.num_clients; ++i) sub_obj += master_instance.transportation_cost[j][i] * y[j * master_instance.num_clients + i];
	for (int i = 0; i < master_instance.num_clients; ++i) sub_obj += master_instance.shortage_penalty[i] * e[i];
	sub_model.add(IloMinimize(env, sub_obj));
	sub_obj.end();

	for (int i = 0; i < master_instance.num_clients; ++i) {
		IloExpr d_expr(env);
		for (int j = 0; j < master_instance.num_facilities; ++j) d_expr += y[j * master_instance.num_clients + i];
		d_expr += e[i];
		sub_model.add(d_expr == demand[i]);
		d_expr.end();
	}
	for (int j = 0; j < master_instance.num_facilities; ++j) {
		IloExpr c_expr(env);
		for (int i = 0; i < master_instance.num_clients; ++i) c_expr += y[j * master_instance.num_clients + i];
		sub_model.add(c_expr <= master_instance.facility_capacity[j] * (x_sol[j] ? 1.0 : 0.0));
		c_expr.end();
	}

	IloCplex sub_cplex(sub_model);
	sub_cplex.setOut(env.getNullStream());
	double ret = 0;
	if (sub_cplex.solve()) {
		 ret = sub_cplex.getObjValue();	
	}
	else {
		cout<< "SolveQxs infeasible!" << endl;
		return 0.0;
	}
	sub_model.end();
	sub_cplex.end();
	return ret;
	
}


std::vector<int> generateFixedVector(int size) {
	std::vector<int> result(size);

	// 随机数生成器
	std::mt19937 rng(static_cast<unsigned int>(std::time(nullptr)));
	std::uniform_int_distribution<int> binary_dist(0, 1);

	// 前一半设为 0 或 1
	for (int i = 0; i < size / 2; ++i) {
		result[i] = binary_dist(rng);
	}

	// 后一半设为 -1
	for (int i = size / 2; i < size; ++i) {
		result[i] = -1;
	}

	// 打乱顺序
	std::shuffle(result.begin(), result.end(), rng);

	return result;
}