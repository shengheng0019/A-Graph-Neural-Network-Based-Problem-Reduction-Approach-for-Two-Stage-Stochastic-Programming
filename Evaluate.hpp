#pragma once
#include <iostream>
#include "data.hpp"
#include "solver.hpp" 
#include <vector>
#include <algorithm>
#include <ilcplex/ilocplex.h>
#include <numeric>


// Estructura para devolver un desglose detallado de los costos
struct EvaluationResult {
	bool is_feasible = true;              // ¿Es la solución factible para todos los escenarios?
	double total_expected_cost = 0.0;     // Costo total esperado
	double first_stage_cost = 0.0;        // Costo fijo de la primera etapa
	double avg_second_stage_cost = 0.0;   // Costo esperado (promedio) de la segunda etapa
};

// =========================================================================
// === FUNCIÓN PARA EVALUAR EL RENDIMIENTO FUERA DE MUESTRA ===
// =========================================================================
/**
 * @brief Evalúa el rendimiento de una solución de primera etapa (x) en un conjunto de escenarios.
 * * @param x_solution El vector de decisión de primera etapa (true si la planta j está abierta).
 * @param evaluation_scenarios El conjunto de escenarios de prueba (fuera de muestra).
 * @param problem_instance Los parámetros fijos del problema (costos, capacidades).
 * @return Una estructura EvaluationResult con el costo total esperado y su desglose.
 */
EvaluationResult evaluate_solution_performance(
	const std::vector<bool>& x_solution,
	const std::vector<Scenario>& evaluation_scenarios,
	const Instance& problem_instance
) {
	EvaluationResult result;
	IloEnv env;

	try {
		// --- Paso 1: Calcular el costo fijo de la primera etapa ---
		// Este costo no depende de los escenarios, solo de la decisión 'x'.
		for (int j = 0; j < problem_instance.num_facilities; ++j) {
			if (x_solution[j]) {
				result.first_stage_cost += problem_instance.open_costs[j];
			}
		}

		double total_second_stage_cost = 0.0;

		// --- Paso 2: Iterar sobre cada escenario de prueba ---
		// Para cada escenario, se resuelve un subproblema de segunda etapa para encontrar
		// el costo operacional mínimo dada la decisión 'x' y la demanda del escenario.
		for (const auto& scenario : evaluation_scenarios) {
			IloModel sub_model(env);

			// Variables de segunda etapa: y_ji (envío), e_i (escasez)
			IloNumVarArray y(env, problem_instance.num_facilities * problem_instance.num_clients, 0.0, IloInfinity);
			IloNumVarArray e(env, problem_instance.num_clients, 0.0, IloInfinity);

			// Objetivo del subproblema: minimizar costos de transporte y penalizaciones
			IloExpr sub_obj(env);
			for (int j = 0; j < problem_instance.num_facilities; ++j) {
				for (int i = 0; i < problem_instance.num_clients; ++i) {
					sub_obj += problem_instance.transportation_cost[j][i] * y[j * problem_instance.num_clients + i];
				}
			}
			for (int i = 0; i < problem_instance.num_clients; ++i) {
				sub_obj += problem_instance.shortage_penalty[i] * e[i];
			}
			sub_model.add(IloMinimize(env, sub_obj));
			sub_obj.end();

			// Restricción de satisfacción de la demanda
			for (int i = 0; i < problem_instance.num_clients; ++i) {
				IloExpr demand_expr(env);
				for (int j = 0; j < problem_instance.num_facilities; ++j) {
					demand_expr += y[j * problem_instance.num_clients + i];
				}
				demand_expr += e[i];
				sub_model.add(demand_expr == scenario.demand[i]); // Usar la demanda del escenario actual
				demand_expr.end();
			}

			// Restricción de capacidad de la planta
			for (int j = 0; j < problem_instance.num_facilities; ++j) {
				IloExpr capacity_expr(env);
				for (int i = 0; i < problem_instance.num_clients; ++i) {
					capacity_expr += y[j * problem_instance.num_clients + i];
				}
				// Vínculo CRÍTICO: La capacidad depende de la decisión 'x' que se está evaluando
				double capacity = problem_instance.facility_capacity[j] * (x_solution[j] ? 1.0 : 0.0);
				sub_model.add(capacity_expr <= capacity);
				capacity_expr.end();
			}

			// Resolver el subproblema para este escenario
			IloCplex sub_cplex(sub_model);
			sub_cplex.setOut(env.getNullStream()); // No mostrar logs del solver

			if (sub_cplex.solve()) {
				total_second_stage_cost += sub_cplex.getObjValue();
			}
			else {
				// Si un solo escenario es infactible, la solución 'x' no es robusta.
				result.is_feasible = false;
				result.total_expected_cost = IloInfinity; // Costo infinito
				env.end();
				return result;
			}
		} // Fin del bucle de escenarios

		// --- Paso 3: Calcular el promedio y el costo total esperado ---
		if (!evaluation_scenarios.empty()) {
			result.avg_second_stage_cost = total_second_stage_cost / evaluation_scenarios.size();
		}
		result.total_expected_cost = result.first_stage_cost + result.avg_second_stage_cost;

	}
	catch (const IloException& e) {
		std::cerr << "Excepción de CPLEX: " << e << std::endl;
		result.is_feasible = false;
	}

	env.end();
	return result;
}