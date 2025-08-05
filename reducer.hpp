#pragma once
#include "data.hpp"
#include "heuristics.hpp"
#include "solver.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <algorithm>
using namespace std;

// --- 4. K-Means聚类并选择代表 (Medoids) ---
namespace Clustering {
	// 计算两个Q向量（特征向量）的欧式距离平方
	double distance_sq(const std::vector<double>& a, const std::vector<double>& b) {
		double dist = 0.0;
		for (size_t i = 0; i < a.size(); ++i) {
			dist += (a[i] - b[i]) * (a[i] - b[i]);
		}
		return dist;
	}

	// K-Means实现，并返回每个簇的代表场景(medoid)
	std::vector<int> kmeans_and_select_medoids(const std::vector<std::vector<double>>& data, int K, int max_iters = 100) {
		int N = data.size(); // 样本数 (场景数)
		if (N <= K) { // 如果场景数不多于K，直接返回所有场景
			std::vector<int> all_indices(N);
			//std::iota(all_indices.begin(), all_indices.end(), 0);
			return all_indices;
		}
		int D = data[0].size(); // 特征维度 (x组合数)

		// 初始化中心点 (K-Means++)
		std::vector<std::vector<double>> centroids(K, std::vector<double>(D));
		std::vector<int> centroid_indices(K);
		std::vector<double> dists(N, std::numeric_limits<double>::max());

		int first_idx = rand() % N;
		centroids[0] = data[first_idx];
		centroid_indices[0] = first_idx;

		for (int k = 1; k < K; ++k) {
			double total_dist = 0;
			for (int i = 0; i < N; ++i) {
				dists[i] = std::min(dists[i], distance_sq(data[i], centroids[k - 1]));
				total_dist += dists[i];
			}
			double cutoff = (double)rand() / RAND_MAX * total_dist;
			double current_sum = 0;
			for (int i = 0; i < N; ++i) {
				current_sum += dists[i];
				if (current_sum >= cutoff) {
					centroids[k] = data[i];
					centroid_indices[k] = i;
					break;
				}
			}
		}

		std::vector<int> labels(N);
		for (int iter = 0; iter < max_iters; ++iter) {
			// 分配
			for (int i = 0; i < N; ++i) {
				double min_dist = std::numeric_limits<double>::max();
				for (int k = 0; k < K; ++k) {
					double dist = distance_sq(data[i], centroids[k]);
					if (dist < min_dist) {
						min_dist = dist;
						labels[i] = k;
					}
				}
			}

			// 更新
			std::vector<std::vector<double>> new_centroids(K, std::vector<double>(D, 0.0));
			std::vector<int> counts(K, 0);
			for (int i = 0; i < N; ++i) {
				for (int d = 0; d < D; ++d) {
					new_centroids[labels[i]][d] += data[i][d];
				}
				counts[labels[i]]++;
			}

			bool changed = false;
			for (int k = 0; k < K; ++k) {
				if (counts[k] > 0) {
					for (int d = 0; d < D; ++d) {
						new_centroids[k][d] /= counts[k];
					}
					if (distance_sq(centroids[k], new_centroids[k]) > 1e-9) {
						changed = true;
					}
					centroids[k] = new_centroids[k];
				}
			}
			if (!changed) break;
		}

		// 从每个簇中选择Medoid（离质心最近的点）
		std::vector<int> selected_scenarios;
		for (int k = 0; k < K; ++k) {
			double min_dist_to_centroid = std::numeric_limits<double>::max();
			int medoid_idx = -1;
			for (int i = 0; i < N; ++i) {
				if (labels[i] == k) {
					double dist = distance_sq(data[i], centroids[k]);
					if (dist < min_dist_to_centroid) {
						min_dist_to_centroid = dist;
						medoid_idx = i;
					}
				}
			}
			if (medoid_idx != -1) {
				selected_scenarios.push_back(medoid_idx);
			}
		}
		return selected_scenarios;
	}
}

// --- 3. 生成所有可能的x组合 ---
/**
 * @brief 根据固定的和未固定的变量，生成所有可能的x决策组合
 * @param fixed_x 描述x状态的向量(-1: 未定, 0: 关闭, 1: 开启)
 * @return 所有可能的x决策(vector<bool>)的列表
 */
std::vector<std::vector<bool>> generate_x_variants(const std::vector<int>& fixed_x) {
	std::vector<std::vector<bool>> all_variants;
	std::vector<int> unfixed_indices;
	for (int i = 0; i < fixed_x.size(); ++i) {
		if (fixed_x[i] == -1) {
			unfixed_indices.push_back(i);
		}
	}

	int num_unfixed = unfixed_indices.size();
	if (num_unfixed > 20) { // 防止组合爆炸，设置一个阈值
		std::cerr << "Warning: Too many unfixed variables (" << num_unfixed << "). This may cause performance issues." << std::endl;
	}
	long long num_variants = 1LL << num_unfixed; // 2^num_unfixed

	for (long long i = 0; i < num_variants; ++i) {
		std::vector<bool> current_variant(fixed_x.size());
		// 先填入固定的值
		for (int j = 0; j < fixed_x.size(); ++j) {
			if (fixed_x[j] != -1) {
				current_variant[j] = (fixed_x[j] == 1);
			}
		}
		// 再根据比特位填入未固定的值
		for (int k = 0; k < num_unfixed; ++k) {
			if ((i >> k) & 1) { // 检查第k位是否为1
				current_variant[unfixed_indices[k]] = true;
			}
			else {
				current_variant[unfixed_indices[k]] = false;
			}
		}
		all_variants.push_back(current_variant);
	}
	return all_variants;
}


// 计算两个场景的距离（平均绝对差）
double scenario_distance(const vector<double>& Qs, const vector<double>& Qt) {
	double sum = 0.0;
	int M = Qs.size();
	for (int i = 0; i < M; ++i)
		sum += (Qs[i] - Qt[i]) * (Qs[i] - Qt[i]);
	return sum / M;
}

// 计算所有场景到聚类中心的距离
int assign_cluster(const vector<vector<double>>& Q, const vector<vector<double>>& centers, int s) {
	int K = centers.size();
	double min_dist = numeric_limits<double>::max();
	int label = 0;
	for (int k = 0; k < K; ++k) {
		double dist = scenario_distance(Q[s], centers[k]);
		if (dist < min_dist) {
			min_dist = dist;
			label = k;
		}
	}
	return label;
}

// 更新聚类中心（取所有成员的均值）
vector<double> compute_center(const vector<vector<double>>& Q, vector<int>& members) {
	int M = Q[0].size();
	vector<double> center(M, 0.0);
	for (int idx : members) {
		for (int j = 0; j < M; ++j)
			center[j] += Q[idx][j];
	}
	for (int j = 0; j < M; ++j)
		center[j] /= members.size();
	return center;
}

void kmeans(const vector<vector<double>>& Q, int K, vector<int>& labels, int max_iter = 100) {
	int S = Q.size();
	int M = Q[0].size();
	vector<vector<double>> centers(K);

	// 1. 随机初始化中心
	vector<int> init_idx(S);
	for (int i = 0; i < S; ++i) init_idx[i] = i;
	random_shuffle(init_idx.begin(), init_idx.end());
	for (int k = 0; k < K; ++k)
		centers[k] = Q[init_idx[k]];

	// 2. 迭代
	labels.assign(S, 0);
	for (int iter = 0; iter < max_iter; ++iter) {
		// (a) 分配标签
		bool changed = false;
		for (int s = 0; s < S; ++s) {
			int new_label = assign_cluster(Q, centers, s);
			if (labels[s] != new_label) changed = true;
			labels[s] = new_label;
		}
		if (!changed) break;

		// (b) 更新中心
		for (int k = 0; k < K; ++k) {
			vector<int> members;
			for (int s = 0; s < S; ++s)
				if (labels[s] == k) members.push_back(s);
			if (!members.empty())
				centers[k] = compute_center(Q, members);
		}
	}
}

// 简化场景选择策略：选平均总成本最低的K个
std::vector<int> select_top_scenarios(const Instance& ins, const std::vector<int>& fixed_x, int K) {
	std::vector<int> selected;

	std::cout << "Step 1: Generating all x variants..." << std::endl;
	std::vector<std::vector<bool>> x_variants = generate_x_variants(fixed_x);
	std::cout << "Generated " << x_variants.size() << " variants of x." << std::endl;

	std::cout << "Step 2: Computing the Q(x,s) matrix..." << std::endl;
	int num_scenarios = ins.scenarios.size();
	int num_variants = x_variants.size();
	
	std::cout << "Begin computing Q_xs matrix." << std::endl;
	IloEnv env;
	std::vector<std::vector<double>> Q_xs(num_scenarios, std::vector<double>(num_variants));
	for (int i = 0; i < num_variants; ++i) {
		int ss = 0;
		for (const auto& scenario : ins.scenarios) {
			IloModel sub_model(env);

			// Variables de segunda etapa: y_ji (envío), e_i (escasez)
			IloNumVarArray y(env, ins.num_facilities * ins.num_clients, 0.0, IloInfinity);
			IloNumVarArray e(env, ins.num_clients, 0.0, IloInfinity);

			// Objetivo del subproblema: minimizar costos de transporte y penalizaciones
			IloExpr sub_obj(env);
			for (int j = 0; j < ins.num_facilities; ++j) {
				for (int i = 0; i < ins.num_clients; ++i) {
					sub_obj += ins.transportation_cost[j][i] * y[j * ins.num_clients + i];
				}
			}
			for (int i = 0; i < ins.num_clients; ++i) {
				sub_obj += ins.shortage_penalty[i] * e[i];
			}
			sub_model.add(IloMinimize(env, sub_obj));
			sub_obj.end();

			for (int i = 0; i < ins.num_clients; ++i) {
				IloExpr demand_expr(env);
				for (int j = 0; j < ins.num_facilities; ++j) {
					demand_expr += y[j * ins.num_clients + i];
				}
				demand_expr += e[i];
				sub_model.add(demand_expr == scenario.demand[i]); // Usar la demanda del escenario actual
				demand_expr.end();
			}

			for (int j = 0; j < ins.num_facilities; ++j) {
				IloExpr capacity_expr(env);
				for (int i = 0; i < ins.num_clients; ++i) {
					capacity_expr += y[j * ins.num_clients + i];
				}
				double capacity = ins.facility_capacity[j] * (x_variants[i][j] ? 1.0 : 0.0);
				sub_model.add(capacity_expr <= capacity);
				capacity_expr.end();
			}

			IloCplex sub_cplex(sub_model);
			sub_cplex.setOut(env.getNullStream()); // No mostrar logs del solver

			if (sub_cplex.solve()) {
				//cout << "i: " << i << " ss: " << ss << endl;
				Q_xs[ss][i] += sub_cplex.getObjValue();
			}
			else {
				cout<<"error!!!"<<endl;
			}
			sub_model.end();
			sub_cplex.end();
			ss++;
		}

	}
	env.end();

	//IloEnv env;
	//std::vector<std::vector<double>> Q_xs(num_scenarios, std::vector<double>(ins.num_clients));
	//for (int s = 0; s < num_scenarios; ++s) {
	//	for (int v = 0; v < ins.num_clients; ++v) {
	//		Q_xs[s][v] = ins.scenarios[s].demand[v];
	//	}
	//	if ((s + 1) % 10 == 0) { // 打印进度
	//		std::cout << "  Computed Q values for " << s + 1 << "/" << num_scenarios << " scenarios." << std::endl;
	//	}
	//}
	//env.end();
	std::cout << "Finished computing Q_xs matrix." << std::endl;

	// 步骤3: 使用K-Means聚类并选择代表
	std::cout << "Step 3: Performing K-Means clustering to select " << K << " medoids..." << std::endl;
	selected = Clustering::kmeans_and_select_medoids(Q_xs, K);
	std::cout << "Clustering complete." << std::endl;

	for (int kk = 0; kk < selected.size(); kk++) {
		cout << selected[kk] << endl;
	}

	return selected;
}

vector<vector<double>>compute_Q_xs(const Instance& ins, const std::vector<int>& fixed_x)
{
	std::cout << "Step 1: Generating all x variants..." << std::endl;
	std::vector<std::vector<bool>> x_variants = generate_x_variants(fixed_x);
	std::cout << "Generated " << x_variants.size() << " variants of x." << std::endl;

	std::cout << "Step 2: Computing the Q(x,s) matrix..." << std::endl;
	int num_scenarios = ins.scenarios.size();
	int num_variants = x_variants.size();

	std::cout << "Begin computing Q_xs matrix." << std::endl;
	IloEnv envQ;
	std::vector<std::vector<double>> Q_xs(num_scenarios, std::vector<double>(num_variants));
	for (int i = 0; i < num_variants; ++i) {
		int ss = 0;
		for (const auto& scenario : ins.scenarios) {
			IloModel sub_model(envQ);

			// Variables de segunda etapa: y_ji (envío), e_i (escasez)
			IloNumVarArray y(envQ, ins.num_facilities * ins.num_clients, 0.0, IloInfinity);
			IloNumVarArray e(envQ, ins.num_clients, 0.0, IloInfinity);

			// Objetivo del subproblema: minimizar costos de transporte y penalizaciones
			IloExpr sub_obj(envQ);
			for (int j = 0; j < ins.num_facilities; ++j) {
				for (int i = 0; i < ins.num_clients; ++i) {
					sub_obj += ins.transportation_cost[j][i] * y[j * ins.num_clients + i];
				}
			}
			for (int i = 0; i < ins.num_clients; ++i) {
				sub_obj += ins.shortage_penalty[i] * e[i];
			}
			sub_model.add(IloMinimize(envQ, sub_obj));
			sub_obj.end();

			for (int i = 0; i < ins.num_clients; ++i) {
				IloExpr demand_expr(envQ);
				for (int j = 0; j < ins.num_facilities; ++j) {
					demand_expr += y[j * ins.num_clients + i];
				}
				demand_expr += e[i];
				sub_model.add(demand_expr == scenario.demand[i]); // Usar la demanda del escenario actual
				demand_expr.end();
			}

			for (int j = 0; j < ins.num_facilities; ++j) {
				IloExpr capacity_expr(envQ);
				for (int i = 0; i < ins.num_clients; ++i) {
					capacity_expr += y[j * ins.num_clients + i];
				}
				double capacity = ins.facility_capacity[j] * (x_variants[i][j] ? 1.0 : 0.0);
				sub_model.add(capacity_expr <= capacity);
				capacity_expr.end();
			}

			IloCplex sub_cplex(sub_model);
			sub_cplex.setOut(envQ.getNullStream()); // No mostrar logs del solver

			if (sub_cplex.solve()) {
				//cout << "i: " << i << " ss: " << ss << endl;
				Q_xs[ss][i] += sub_cplex.getObjValue();
			}
			else {
				cout << "error!!!" << endl;
			}
			sub_model.end();
			sub_cplex.end();
			ss++;
		}
		cout << "complete i: " << i << endl;
	}
	envQ.end();
	return Q_xs;
}

vector<vector<double>>compute_Q_xs2(const Instance& ins, const std::vector<int>& fixed_x)
{
	int num_scenarios = ins.scenarios.size();
	std::vector<std::vector<double>> Q_xs(num_scenarios, std::vector<double>(ins.num_clients));
	for (int s = 0; s < num_scenarios; ++s) {
		for (int v = 0; v < ins.num_clients; ++v) {
			Q_xs[s][v] = ins.scenarios[s].demand[v];
		}
		if ((s + 1) % 10 == 0) { // 打印进度
			std::cout << "  Computed Q values for " << s + 1 << "/" << num_scenarios << " scenarios." << std::endl;
		}
	}
	return Q_xs;
}


std::pair<std::vector<int>, std::vector<double>> solveSSS_CPLEX(
	const Instance& ins, 
	const std::vector<int>& fixed_x,
	const std::vector<std::vector<double>>& Q_xs,
	int K
) {
	IloEnv env;
	try {
		std::vector<std::vector<bool>> x_variants = generate_x_variants(fixed_x);
		int S = ins.scenarios.size();
		int X = Q_xs[0].size();

		IloModel model(env);

		// 决策变量
		IloNumVarArray w(env, S, 0.0, 1.0);               // 权重
		IloBoolVarArray z(env, S);                        // 场景是否被选中
		IloNumVarArray r(env, X, 0.0, IloInfinity);       // 误差项（残差）

		// 目标函数：min sum_x r_x
		IloExpr obj(env);
		for (int x = 0; x < X; ++x) {
			obj += r[x];
		}
		model.add(IloMinimize(env, obj));
		obj.end();

		// r_x >= |sum_s h_s Q[x][s] - sum_s w_s Q[x][s]|
		for (int x = 0; x < X; ++x) {
			double full_avg = 0.0;
			for (int s = 0; s < S; ++s) {
				full_avg += Q_xs[s][x];
			}
			IloExpr weighted(env);
			for (int s = 0; s < S; ++s) {
				weighted += w[s] * Q_xs[s][x];
			}
			model.add(r[x] >= double(full_avg / S) - weighted);
			model.add(r[x] >= weighted - double(full_avg/S));
			weighted.end();
		}

		// w_s <= M * z_s
		double M = 1.0; // 因为 w_s 上限是 1.0
		for (int s = 0; s < S; ++s) {
			model.add(w[s] <= M * z[s]);
		}

		// sum_s z_s <= K
		IloExpr z_sum(env);
		for (int s = 0; s < S; ++s) z_sum += z[s];
		model.add(z_sum <= K);
		z_sum.end();

		// sum_s w_s == 1.0  (总概率为1)
		IloExpr w_sum(env);
		for (int s = 0; s < S; ++s) w_sum += w[s];
		model.add(w_sum == 1.0);
		w_sum.end();

		// 求解
		IloCplex cplex(model);
		//cplex.setOut(env.getNullStream()); // 可屏蔽输出
		cplex.setParam(IloCplex::Param::TimeLimit, 60.0);
		cplex.solve();


		cout << "objective: " << cplex.getObjValue() << endl;

		// 输出解
		std::vector<int> selected;
		std::vector<double> weights;
		for (int s = 0; s < S; ++s) {
			if (cplex.getValue(z[s]) > 0.5) {
				selected.push_back(s);
				weights.push_back(cplex.getValue(w[s]));
			}

		}

		env.end();
		return { selected, weights };
	}
	catch (IloException& e) {
		std::cerr << "CPLEX exception: " << e << std::endl;
		env.end();
		return { {}, {} };
	}
}
