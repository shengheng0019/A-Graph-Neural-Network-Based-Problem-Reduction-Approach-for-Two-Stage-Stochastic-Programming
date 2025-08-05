#include <iostream>
#include "data.hpp"
#include "solver.hpp"
#include "heuristics.hpp"
#include "reducer.hpp"
#include "Benders.hpp"
#include "SAA.hpp"
#include "Evaluate.hpp"


int main() {

	int m = 30;  // 设施数
	int n = 100;  // 客户数
	int N = 300; // 场景数
	vector<int> Ks = {5,10,15,20};
	// --- Step 1: 生成随机算例 ---
	std::cout << "--- Generating instance ---" << std::endl;
	Instance ins;
	ins = generate_random_instance(m, n, N);
	string outputFileName = "experiment_results3.txt";
	string outputFileName2 = "experiment_results4.txt";

	//PR preprocessing
	// Vector to store all solutions
	clock_t PR_start_time = clock();
	vector<vector<bool>>all_x;
	std::vector<SolutionResult> all_solutions;
	all_solutions.reserve(ins.scenarios.size());

	CplexDirectSolver solver2(ins);

	// Loop through each scenario and solve it
	for (const auto& sc : ins.scenarios) {
		SolutionResult res = solver2.solve_for_scenario(sc);
		all_solutions.push_back(res);
		all_x.push_back(res.x_solution);
	}

	auto avg_open = average_solution(all_x);

	std::vector<int> fixed_x(m, -1);
	for (int i = 0; i < m; ++i) {
		cout << avg_open[i] << endl;
		if (avg_open[i] > 0.95)
			fixed_x[i] = 1;
		else if (avg_open[i] < 0.05)
			fixed_x[i] = 0;
		else
			fixed_x[i] = -1; // 未决策变量
	}
	std::vector<int>fixed_x2 = generateFixedVector(m);

	vector<vector<double>>Q = compute_Q_xs2(ins, fixed_x);

	ofstream outputFile(outputFileName);
	ofstream outputFile2(outputFileName2);
	for (int kk = 0; kk < Ks.size(); kk++) {
		int K = Ks[kk];  // 选取的场景数
		outputFile << K << endl;
		outputFile2 << K << endl;

		// --- Step 2: 将算例写入文件 ---
		//std::string filename = "instance_m5_n10_s10.txt";
		//try {
		//	std::cout << "\n--- Writing instance to file ---" << std::endl;
		//	write_instance_to_txt(ins, filename);
		//}
		//catch (const std::exception& e) {
		//	std::cerr << "Error: " << e.what() << std::endl;
		//	return 1;
		//}

		//// --- Step 3: 从文件读取算例 ---
		//try {
		//	std::cout << "\n--- Reading instance from file ---" << std::endl;
		//	ins = read_instance_from_txt(filename);
		//}
		//catch (const std::exception& e) {
		//	std::cerr << "Error: " << e.what() << std::endl;
		//	return 1;
		//}


		// --- Direct CPLEX ---
		/*clock_t start_time = clock();
		CplexDirectSolver direct_solver(ins);
		SolutionResult direct_result = direct_solver.solve_direct_cplex();
		clock_t end_time = clock();

		std::cout << "--- Direct CPLEX Solution ---" << std::endl;
		if (direct_result.solution_found) {
			std::cout << "Objective Value: " << direct_result.objective_value << std::endl;
			for (int i = 0; i < direct_result.x_solution.size(); i++) {
				if(direct_result.x_solution[i] > 0.0001) std::cout << "x[" << i << "] = " << direct_result.x_solution[i] << std::endl;
			}
			std::cout << "Time Taken: " << (double)(end_time - start_time) / CLOCKS_PER_SEC * 1000 << " milliseconds" << std::endl;
		}*/



		//// --- Benders Decomposition ---
		//clock_t benders_start_time = clock();
		//BendersSolver benders_solver(ins, 0.001, 50); // Adjust gap and max iterations as needed
		//SolutionResult benders_result = benders_solver.solve_benders();
		//clock_t benders_end_time = clock();
		//
		//std::cout << "\n--- Benders Decomposition Solution ---" << std::endl;
		//if (benders_result.solution_found) {
		//	std::cout << "Objective Value: " << benders_result.objective_value << std::endl;
		//	std::cout << "Time Taken: " << (double)(benders_end_time - benders_start_time) / CLOCKS_PER_SEC * 1000 << " milliseconds" << std::endl;
		//}




		//----------- Out of sample ----------
		int NUM_EVALUATION_SCENARIOS = N * 0.8;
		std::vector<Scenario> oos_scenarios;
		std::default_random_engine rng(123);
		std::uniform_real_distribution<> dist_d(10, 50);
		for (int s = 0; s < NUM_EVALUATION_SCENARIOS; ++s) {
			Scenario sc;
			sc.id = s;
			sc.demand.resize(ins.num_clients);
			for (int i = 0; i < ins.num_clients; ++i) {
				sc.demand[i] = dist_d(rng);
			}
			oos_scenarios.push_back(sc);
		}


		std::cout << "--- Solving with Sample Average Approximation (SAA) --- full ------" << std::endl;


		SaaSolver saa_solver(ins, 1, N, 1);
		SolutionResult saa_result = saa_solver.solve();
		clock_t evaluate_end_time = clock();
		std::cout << "x_solution: ";
		for (int i = 0; i < saa_result.x_solution.size(); i++) {
			if (saa_result.x_solution[i] > 0.1) {
				cout << i << "  ";
			}
		}
		cout << endl;
		std::cout << "---------------------------------Total expected cost: " << saa_result.objective_value << std::endl;


		// --- SAA ---
		for (int saaNo = 0; saaNo < 10; saaNo++) {
			clock_t evaluate_start_time = clock();
			// Define SAA parameters
			const int M_REPLICATIONS = 1;        // Number of SAA replications
			int N_PRIME_SOLVE = K;        // Sample size for solving each replication
			const int N_DPRIME_EVAL = 1;       // Sample size for evaluating final candidates

			std::cout << "--- Solving with Sample Average Approximation (SAA) --- " << saaNo << " ------" << std::endl;
			//std::cout << "Parameters: M=" << M_REPLICATIONS << ", N'=" << N_PRIME_SOLVE << ", N''=" << N_DPRIME_EVAL << "\n" << std::endl;

			SaaSolver saa_solver(ins, M_REPLICATIONS, N_PRIME_SOLVE, N_DPRIME_EVAL);
			SolutionResult saa_result = saa_solver.solve();
			clock_t evaluate_end_time = clock();


			std::cout << "\n--- SAA  Result ---" << std::endl;
			//std::cout << "Status:                " << saa_result.status_message << std::endl;
			std::cout << "Time Taken: " << (double)(evaluate_end_time - evaluate_start_time) / CLOCKS_PER_SEC * 1000 << " milliseconds" << std::endl;
			/*if (saa_result.solution_found) {
				std::cout << "Estimated Objective:   " << saa_result.objective_value << " (Best solution's cost evaluated on " << N_DPRIME_EVAL << " scenarios)" << std::endl;
				std::cout << "Statistical Lower Bound: " << saa_result.statistical_lower_bound << " (Average of " << saa_result.replications << " replication values)" << std::endl;
				double gap = (saa_result.objective_value - saa_result.statistical_lower_bound) / (1 + std::abs(saa_result.objective_value));
				std::cout << "Optimality Gap (est.): " << gap * 100 << "%" << std::endl;

				std::cout << "\nRecommended Facilities to Open: ";
				for (size_t j = 0; j < saa_result.x_solution.size(); ++j) {
					if (saa_result.x_solution[j]) std::cout << j << " ";
				}

				std::cout << std::endl;
			}*/

			//Out of Sample Performance
			EvaluationResult performance = evaluate_solution_performance(saa_result.x_solution, oos_scenarios, ins);
			std::cout << "--- SAA Out of Sample Performance ---" << std::endl;
			std::cout << "x_solution: ";
			for (int i = 0; i < saa_result.x_solution.size(); i++) {
				if (saa_result.x_solution[i] > 0.1) {
					cout << i << "  ";
					outputFile2 << i << "  ";
				}
			}
			cout << endl;
			outputFile2 << endl;
			std::cout << "---------------------------------Total expected cost: " << performance.total_expected_cost << std::endl;
			outputFile<<performance.total_expected_cost<<endl;

		}
		outputFile<<endl;


		// --- Problem Reduction ---

		
		auto result = solveSSS_CPLEX(ins, fixed_x, Q, K);
		auto selected_scenarios = result.first;
		auto selected_percentages = result.second;

		std::cout << "Selected scenario indices: ";
		for (auto s : selected_scenarios)
			std::cout << s << " ";
		std::cout << std::endl;


		// 3. Create solver and call the new function
		std::vector<Scenario> reduced_scenarios;
		for (int i = 0; i < selected_scenarios.size(); ++i) {
			reduced_scenarios.push_back(ins.scenarios[selected_scenarios[i]]);
		}

		CplexDirectSolver solver(ins);
		vector<int>fixed_x3(m, -1);
		SolutionResult reduced_result = solver.solve_reduced_model(fixed_x, reduced_scenarios, selected_percentages);

		clock_t PR_end_time = clock();

		// 4. Print the results of the reduced model
		std::cout << "--- Reduced Model Solution ---" << std::endl;
		//std::cout << "Status: " << reduced_result.status_message << std::endl;
		std::cout << "Time Taken: " << (double)(PR_end_time - PR_start_time) / CLOCKS_PER_SEC * 1000 << " milliseconds" << std::endl;

		//if (reduced_result.solution_found) {
		//	std::cout << "Objective Value: " << reduced_result.objective_value << std::endl;
		//	std::cout << " Optimal Solution (x):" << std::endl;
		//	std::cout << "  Facilities to Open: ";
		//	for (size_t j = 0; j < reduced_result.x_solution.size(); ++j) {
		//		if (reduced_result.x_solution[j]) {
		//			std::cout << j << " ";
		//		}
		//	}
		//	std::cout << std::endl;
		//}

		//----------Evalue Out of Sample Performance---------
		vector<bool> solution_to_test = reduced_result.x_solution;
		std::cout << "x_solution: ";
		for (int i = 0; i < reduced_result.x_solution.size(); i++) {
			if (reduced_result.x_solution[i] > 0.1) {
				cout << i << "  ";
				outputFile2 << i << "  ";
			}
		}
		cout << endl;
		outputFile2 << endl;
		EvaluationResult performance = evaluate_solution_performance(solution_to_test, oos_scenarios, ins);
		std::cout << "--- PR Out of Sample Performance ---" << std::endl;
		std::cout << "-----------------------------------------Total expected cost: " << performance.total_expected_cost << std::endl;
		outputFile << performance.total_expected_cost << endl;

	}
	outputFile.close();
	outputFile2.close();
}
