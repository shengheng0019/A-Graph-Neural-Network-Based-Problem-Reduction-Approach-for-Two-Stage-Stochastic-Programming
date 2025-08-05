#pragma once
#include <vector>
#include <random>
#include <fstream>
#include <sstream>

struct Scenario {
	int id;
	std::vector<int> demand; // 场景下每个客户的需求 d_j^(s)
	double probability;
};

struct Instance {
	int num_facilities;
	int num_clients;
	std::vector<int> open_costs; // f_i
	std::vector<std::vector<int>> transportation_cost; // 运输成本 c_ij
	std::vector<int> shortage_penalty; // 缺货惩罚 sigma_i
	std::vector<int> facility_capacity; // 设施容量 u_j
	std::vector<Scenario> scenarios;
};

// 生成N个场景，随机成本
Instance generate_random_instance(int m, int n, int N) {
	Instance ins;
	ins.num_facilities = m;
	ins.num_clients = n;
	ins.open_costs.resize(m);
	std::default_random_engine rng(42);
	std::uniform_real_distribution<> dist_f(500, 1000);
	std::uniform_real_distribution<> dist_s(100, 400); //缺货惩罚
	std::uniform_real_distribution<> dist_c(5, 10); //运输成本
	std::uniform_real_distribution<> dist_u(100, 200); //u_j
	std::uniform_real_distribution<> dist_d(10, 50); // 客户需求范围

	for (int i = 0; i < m; ++i)
		ins.open_costs[i] = dist_f(rng);

	for(int i = 0; i < n; ++i)
		ins.shortage_penalty.push_back(dist_s(rng));

	for(int i = 0; i < m; ++i)
		ins.facility_capacity.push_back(dist_u(rng));

	for(int i = 0; i < m; ++i)
		ins.transportation_cost.push_back(std::vector<int>(n));
	for (int i = 0; i < m; ++i)
		for (int j = 0; j < n; ++j)
			ins.transportation_cost[i][j] = dist_c(rng);


	for (int s = 0; s < N; ++s) {
		Scenario sc;
		sc.demand.resize(n);
		sc.id = s;
		for (int j = 0; j < n; ++j)
			sc.demand[j] = dist_d(rng);
		ins.scenarios.push_back(sc);
	}
	return ins;
}


// --- 2. 将算例写入TXT文件的函数 ---
/**
 * @brief 将Instance对象的数据写入指定的文本文件。
 * @param ins 要写入的Instance对象。
 * @param filename 目标文件名。
 */
void write_instance_to_txt(const Instance& ins, const std::string& filename) {

	std::ofstream outfile(filename);
	if (!outfile.is_open()) {
		throw std::runtime_error("Cannot open file for writing: " + filename);
	}

	// 写入基本维度
	outfile << ins.num_facilities << " " << ins.num_clients << " " << ins.scenarios.size() << "\n\n";

	// 写入建厂成本
	for (size_t i = 0; i < ins.open_costs.size(); ++i) {
		outfile << ins.open_costs[i] << (i == ins.open_costs.size() - 1 ? "" : " ");
	}
	outfile << "\n\n";

	// 写入工厂容量
	for (size_t i = 0; i < ins.facility_capacity.size(); ++i) {
		outfile << ins.facility_capacity[i] << (i == ins.facility_capacity.size() - 1 ? "" : " ");
	}
	outfile << "\n\n";

	// 写入缺货惩罚
	for (size_t i = 0; i < ins.shortage_penalty.size(); ++i) {
		outfile << ins.shortage_penalty[i] << (i == ins.shortage_penalty.size() - 1 ? "" : " ");
	}
	outfile << "\n\n";

	// 写入运输成本矩阵
	for (int i = 0; i < ins.num_facilities; ++i) {
		for (int j = 0; j < ins.num_clients; ++j) {
			outfile << ins.transportation_cost[i][j] << (j == ins.num_clients - 1 ? "" : " ");
		}
		outfile << "\n";
	}
	outfile << "\n";

	// 写入所有场景
	for (const auto& sc : ins.scenarios) {
		outfile << sc.id << "\n";
		for (size_t i = 0; i < sc.demand.size(); ++i) {
			outfile << sc.demand[i] << (i == sc.demand.size() - 1 ? "" : " ");
		}
		outfile << "\n";
	}

	outfile.close();
	std::cout << "Instance successfully written to " << filename << std::endl;
}

// --- 3. 从TXT文件读取算例的函数 ---
/**
 * @brief 从指定的文本文件读取数据并构建一个Instance对象。
 * @param filename 源文件名。
 * @return 构建好的Instance对象。
 */
Instance read_instance_from_txt(const std::string& filename) {
	std::ifstream infile(filename);
	if (!infile.is_open()) {
		throw std::runtime_error("Cannot open file for reading: " + filename);
	}

	Instance ins;
	std::string line;
	int num_scenarios;

	// 读取基本维度
	infile >> ins.num_facilities >> ins.num_clients >> num_scenarios;

	// 调整向量大小
	ins.open_costs.resize(ins.num_facilities);
	ins.facility_capacity.resize(ins.num_facilities);
	ins.shortage_penalty.resize(ins.num_clients);
	ins.transportation_cost.resize(ins.num_facilities, std::vector<int>(ins.num_clients));

	// 读取建厂成本
	for (int i = 0; i < ins.num_facilities; ++i) infile >> ins.open_costs[i];

	// 读取工厂容量
	for (int i = 0; i < ins.num_facilities; ++i) infile >> ins.facility_capacity[i];

	// 读取缺货惩罚
	for (int i = 0; i < ins.num_clients; ++i) infile >> ins.shortage_penalty[i];

	// 读取运输成本矩阵
	for (int i = 0; i < ins.num_facilities; ++i) {
		for (int j = 0; j < ins.num_clients; ++j) {
			infile >> ins.transportation_cost[i][j];
		}
	}

	// 读取所有场景
	for (int s = 0; s < num_scenarios; ++s) {
		Scenario sc;
		sc.demand.resize(ins.num_clients);
		infile >> sc.id;
		for (int i = 0; i < ins.num_clients; ++i) {
			infile >> sc.demand[i];
		}
		ins.scenarios.push_back(sc);
	}

	infile.close();
	std::cout << "Instance successfully read from " << filename << std::endl;
	return ins;
}