#include <iostream>
#include "data.hpp"
#include "solver.hpp" 
#include <vector>
#include <algorithm>
#include <ilcplex/ilocplex.h>
#include <numeric>


// =========================================================================
// === Solver 3: Sample Average Approximation (SAA) ===
// =========================================================================

class SaaSolver {
private:
	const Instance& master_instance;
	IloEnv env;
	int num_replications; // M
	int sample_size_N_prime; // N' for solving
	int sample_size_N_double_prime; // N'' for evaluation
	std::default_random_engine rng;

	// Helper to solve the deterministic equivalent for a given set of scenarios
	std::pair<double, std::vector<bool>> solve_deterministic_equivalent(const std::vector<Scenario>& scenario_sample) {
		std::vector<bool> x_sol(master_instance.num_facilities, false);
		double obj_val = -1.0;

		Instance sample_ins = master_instance;
		sample_ins.scenarios = scenario_sample;

		IloModel model(env);
		try {
			IloNumVarArray x(env, sample_ins.num_facilities, 0, 1, ILOBOOL);
			IloNumVarArray y(env, sample_ins.num_facilities * sample_ins.num_clients * sample_ins.scenarios.size(), 0.0, IloInfinity);
			IloNumVarArray e(env, sample_ins.num_clients * sample_ins.scenarios.size(), 0.0, IloInfinity);

			IloExpr objective(env);
			for (int j = 0; j < sample_ins.num_facilities; ++j) {
				objective += sample_ins.open_costs[j] * x[j];
			}

			IloExpr second_stage_costs(env);
			for (size_t s = 0; s < sample_ins.scenarios.size(); ++s) {
				for (int j = 0; j < sample_ins.num_facilities; ++j) {
					for (int i = 0; i < sample_ins.num_clients; ++i) {
						int y_idx = s * (sample_ins.num_facilities * sample_ins.num_clients) + j * sample_ins.num_clients + i;
						second_stage_costs += sample_ins.transportation_cost[j][i] * y[y_idx];
					}
				}
				for (int i = 0; i < sample_ins.num_clients; ++i) {
					int e_idx = s * sample_ins.num_clients + i;
					second_stage_costs += sample_ins.shortage_penalty[i] * e[e_idx];
				}
			}
			objective += second_stage_costs / sample_ins.scenarios.size();
			model.add(IloMinimize(env, objective));
			objective.end();
			second_stage_costs.end();

			for (size_t s = 0; s < sample_ins.scenarios.size(); ++s) {
				for (int i = 0; i < sample_ins.num_clients; ++i) {
					IloExpr demand_expr(env);
					for (int j = 0; j < sample_ins.num_facilities; ++j) {
						demand_expr += y[s * (sample_ins.num_facilities * sample_ins.num_clients) + j * sample_ins.num_clients + i];
					}
					demand_expr += e[s * sample_ins.num_clients + i];
					model.add(demand_expr == sample_ins.scenarios[s].demand[i]);
					demand_expr.end();
				}
				for (int j = 0; j < sample_ins.num_facilities; ++j) {
					IloExpr capacity_expr(env);
					for (int i = 0; i < sample_ins.num_clients; ++i) {
						capacity_expr += y[s * (sample_ins.num_facilities * sample_ins.num_clients) + j * sample_ins.num_clients + i];
					}
					model.add(capacity_expr <= sample_ins.facility_capacity[j] * x[j]);
					capacity_expr.end();
				}
			}

			IloCplex cplex(model);
			cplex.setOut(env.getNullStream());

			if (cplex.solve()) {
				obj_val = cplex.getObjValue();
				for (int j = 0; j < sample_ins.num_facilities; ++j) {
					if (cplex.getValue(x[j]) > 0.9) x_sol[j] = true;
				}
			}
		}
		catch (...) { /* ignore exceptions for simplicity in this context */ }

		return { obj_val, x_sol };
	}

	// Helper to evaluate a given solution x against a large sample of scenarios
	double evaluate_solution(const std::vector<bool>& x_sol, const std::vector<Scenario>& eval_scenarios) {
		double first_stage_cost = 0;
		for (int j = 0; j < master_instance.num_facilities; ++j) {
			if (x_sol[j]) {
				first_stage_cost += master_instance.open_costs[j];
			}
		}

		double total_second_stage_cost = 0;
		for (const auto& scenario : eval_scenarios) {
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
				sub_model.add(d_expr == scenario.demand[i]);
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
			if (sub_cplex.solve()) {
				total_second_stage_cost += sub_cplex.getObjValue();
			}
			else {
				return IloInfinity; // Infeasible solution
			}
		}

		return first_stage_cost + (total_second_stage_cost / eval_scenarios.size());
	}


public:
	SaaSolver(const Instance& instance, int replications, int n_prime, int n_double_prime)
		: master_instance(instance),
		num_replications(replications),
		sample_size_N_prime(n_prime),
		sample_size_N_double_prime(n_double_prime),
		rng(std::random_device{}()) // Seed with a real random device
	{
		if (n_prime > master_instance.scenarios.size() || n_double_prime > master_instance.scenarios.size()) {
			throw std::runtime_error("Sample sizes cannot be larger than the master set of scenarios.");
		}
	}

	~SaaSolver() { env.end(); }

	SolutionResult solve() {
		std::vector<double> replication_obj_values;
		std::vector<std::vector<bool>> candidate_solutions;

		// --- SAA Main Loop ---
		for (int m = 0; m < num_replications; ++m) {
			std::cout << "SAA Replication " << m + 1 << "/" << num_replications << "..." << std::endl;

			// 1. Create the N' sample
			std::vector<Scenario> all_scenarios = master_instance.scenarios;
			std::shuffle(all_scenarios.begin(), all_scenarios.end(), rng);
			std::vector<Scenario> scenario_sample(all_scenarios.begin(), all_scenarios.begin() + sample_size_N_prime);

			// 2. Solve the deterministic equivalent for the sample
			std::pair<double, std::vector<bool>> resultt = solve_deterministic_equivalent(scenario_sample);
			auto obj_val = resultt.first;
			auto x_sol = resultt.second;

			if (obj_val > 0) {
				replication_obj_values.push_back(obj_val);
				candidate_solutions.push_back(x_sol);
			}
		}
		SolutionResult result;
		if (candidate_solutions.empty()) {
			cout << "SAA failed: No feasible solutions found in any replication." << endl;
			return result;
		}

		// 3. Evaluate all candidate solutions to find the best one
		std::cout << "\nEvaluating " << candidate_solutions.size() << " candidate solutions..." << std::endl;
		std::vector<Scenario> all_scenarios = master_instance.scenarios;
		std::shuffle(all_scenarios.begin(), all_scenarios.end(), rng);
		std::vector<Scenario> eval_sample(all_scenarios.begin(), all_scenarios.begin() + sample_size_N_double_prime);

		double best_evaluated_cost = IloInfinity;
		std::vector<bool> best_x_solution;

		for (const auto& candidate_x : candidate_solutions) {
			double estimated_cost = evaluate_solution(candidate_x, eval_sample);

			if (estimated_cost < best_evaluated_cost) {
				best_evaluated_cost = estimated_cost;
				best_x_solution = candidate_x;
			}
		}

		// 4. Calculate statistical bounds
		
		result.solution_found = true;
		result.replications = num_replications;
		result.x_solution = best_x_solution;
		result.objective_value = best_evaluated_cost; // The estimated cost of the best solution

		double sum_of_obj_vals = std::accumulate(replication_obj_values.begin(), replication_obj_values.end(), 0.0);
		result.statistical_lower_bound = sum_of_obj_vals / replication_obj_values.size();
		result.statistical_upper_bound = best_evaluated_cost;
		result.status_message = "SAA finished. Best candidate solution selected.";

		env.end();
		return result;
	}
};