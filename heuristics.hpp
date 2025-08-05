#pragma once
#include "data.hpp"
#include <vector>
#include <algorithm>

struct SubProblemSolution {
	int scenario_id;
	std::vector<int> facility_locations; // 选址决策 y_j
	std::vector<std::vector<double>> flow; // 运输量 x_ij
	std::vector<double> shortage; // 缺货量 e_i
	double objective_value;
};

// 启发式：对于每个场景，开设客户最近的k个设施
std::vector<std::vector<int>> heuristic_solve(const Instance& ins, int top_k = 2) {
	int m = ins.num_facilities;
	int n = ins.num_clients;
	int N = ins.scenarios.size();

	std::vector<std::vector<int>> solutions(N, std::vector<int>(m, 0));
	for (int scenario_id = 0; scenario_id < N; ++scenario_id) {
		SubProblemSolution solution;
		auto scenario = ins.scenarios[scenario_id];
		solution.scenario_id = scenario.id;
		solution.facility_locations.resize(ins.num_facilities, 0); // 初始化为0
		solution.flow.resize(ins.num_clients, std::vector<double>(ins.num_facilities, 0.0));
		solution.shortage.resize(ins.num_clients, 0.0);
		solution.objective_value = 0.0;

		// 简单的贪心算法：选择能满足最多需求的设施
		std::vector<std::pair<int, double>> facility_utility;
		for (int j = 0; j < ins.num_facilities; ++j) {
			int utility = 0;
			for (int i = 0; i < ins.num_clients; ++i) {
				utility += std::min(scenario.demand[i], ins.facility_capacity[j]);
			}
			facility_utility.push_back({ j, utility - ins.open_costs[j] }); // 考虑固定成本
		}

		// 按照utility排序
		std::sort(facility_utility.begin(), facility_utility.end(), [](const auto& a, const auto& b) {
			return a.second > b.second;
		});

		// 选择utility最大的设施
		double total_demand_met = 0.0;
		for(int i = 0; i < facility_utility.size(); ++i) {
			auto fu = facility_utility[i];
			auto facility_index = fu.first;
			auto utility = fu.second;
			if (utility > 0) {
				solution.facility_locations[facility_index] = 1; // 选址
				int facility_capacity_used = 0;
				for (int i = 0; i < ins.num_clients; ++i) {
					int flow_ij = std::min(scenario.demand[i], ins.facility_capacity[facility_index] - facility_capacity_used);
					solution.flow[i][facility_index] = flow_ij;
					facility_capacity_used += flow_ij;
					solution.shortage[i] = std::max(0, scenario.demand[i] - flow_ij); // 计算缺货
					total_demand_met += flow_ij;
				}
				solution.objective_value += ins.open_costs[facility_index]; // 加上固定成本
			}
		}

		// 计算总成本
		for (int i = 0; i < ins.num_clients; ++i) {
			for (int j = 0; j < ins.num_facilities; ++j) {
				solution.objective_value += ins.transportation_cost[j][i] * solution.flow[i][j];
			}
			solution.objective_value += ins.shortage_penalty[i] * solution.shortage[i];
		}
		solutions.push_back(solution.facility_locations);
	}

	return solutions;
}

// 聚合场景解，返回平均开设比例
std::vector<double> average_solution(const std::vector<std::vector<bool>>& solutions) {
	int m = solutions[0].size();
	int N = solutions.size();
	std::vector<double> avg(m, 0.0);
	for (int s = 0; s < N; ++s)
		for (int i = 0; i < m; ++i)
			avg[i] += solutions[s][i];
	for (int i = 0; i < m; ++i)
		avg[i] /= N;
	return avg;
}

std::vector<std::vector<double>>ComputeSecondStage(const Instance& ins, const std::vector<int>& fixed_x)
{

}
