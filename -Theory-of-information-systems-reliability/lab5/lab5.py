import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import networkx as nx
from scipy.integrate import odeint
from IPython.display import display, Math

# СМО с m каналами и бесконечной очередью

class QueueingSystem:
    def __init__(self, lambda_val, mu_val, m):
        """
        Инициализация СМО с m каналами и бесконечной очередью
        
        Параметры:
        lambda_val - интенсивность входящего потока заявок
        mu_val - интенсивность обслуживания заявок
        m - количество каналов обслуживания
        """
        self.lambda_val = lambda_val
        self.mu_val = mu_val
        self.m = m
        self.rho = lambda_val / (m * mu_val)  # Загрузка системы
    
    def draw_graph(self):
        """
        Построение графа состояний СМО
        """
        G = nx.DiGraph()
        
        # Создание узлов (состояний системы)
        states = [f"S{i}" for i in range(self.m + 5)]  # Показываем первые m+5 состояний
        G.add_nodes_from(states)
        
        # Добавление переходов между состояниями
        for i in range(len(states) - 1):
            G.add_edge(states[i], states[i+1], label=f"λ")
        
        for i in range(1, len(states)):
            rate = min(i, self.m) * self.mu_val
            G.add_edge(states[i], states[i-1], label=f"{rate:.2f}")
        
        # Отрисовка графа
        plt.figure(figsize=(12, 6))
        pos = nx.spring_layout(G, seed=42)
        
        # Рисуем узлы
        nx.draw_networkx_nodes(G, pos, node_size=2000, node_color='lightblue', edgecolors='black')
        nx.draw_networkx_labels(G, pos, font_size=12)
        
        # Рисуем ребра с изгибом для избегания наложений
        curved_edges = [edge for edge in G.edges]
        nx.draw_networkx_edges(G, pos, edgelist=curved_edges, connectionstyle='arc3,rad=0.2', 
                              arrows=True, arrowsize=15)
        
        # Добавляем метки на ребра
        edge_labels = {(u, v): d['label'] for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10)
        
        # Добавляем многоточие для обозначения бесконечной очереди
        plt.text(pos[states[-1]][0] + 0.2, pos[states[-1]][1], "...", fontsize=20)
        
        plt.title("Граф состояний СМО с m каналами и бесконечной очередью")
        plt.axis('off')
        plt.show()
    
    def show_differential_equations(self):
        """
        Вывод системы дифференциальных уравнений
        """
        print("Система дифференциальных уравнений Колмогорова:")
        print(f"dP_0(t)/dt = -λP_0(t) + μP_1(t)")
        
        for i in range(1, self.m):
            print(f"dP_{i}(t)/dt = λP_{i-1}(t) - (λ + {i}μ)P_{i}(t) + {i+1}μP_{i+1}(t)")
        
        print(f"dP_{self.m}(t)/dt = λP_{self.m-1}(t) - (λ + {self.m}μ)P_{self.m}(t) + {self.m}μP_{self.m+1}(t)")
        print(f"dP_k(t)/dt = λP_{k-1}(t) - (λ + {self.m}μ)P_k(t) + {self.m}μP_{k+1}(t), k > {self.m}")
        
        print("\nУсловие нормировки:")
        print("∑P_k(t) = 1, k ≥ 0")
    
    def steady_state(self):
        """
        Вычисление установившегося (предельного) состояния системы
        """
        print("Вычисление установившегося состояния:")
        
        # Для установившегося режима dP_k(t)/dt = 0
        print("Для установившегося режима dP_k(t)/dt = 0")
        
        print("\nПредельные вероятности состояний:")
        rho = self.lambda_val / self.mu_val
        
        print(f"P_0 = [1 + ∑(ρ^k/k!) (для k от 1 до m) + (ρ^m/(m!)) * (ρ/m)/(1-ρ/m)]^(-1)")
        
        for k in range(1, self.m + 1):
            print(f"P_{k} = (ρ^{k}/{k}!)P_0")
        
        print(f"P_k = (ρ^k/(m^(k-m)*m!))P_0, k > {self.m}")
        
        # Условие существования стационарного режима
        print(f"\nУсловие существования стационарного режима: ρ/m < 1")
        if self.rho < 1:
            print(f"Загрузка системы ρ/m = {self.rho:.4f} < 1, стационарный режим существует")
        else:
            print(f"Загрузка системы ρ/m = {self.rho:.4f} ≥ 1, стационарный режим не существует")
    
    def calculate_p0(self):
        """
        Расчет вероятности P0 для стационарного режима
        """
        rho = self.lambda_val / self.mu_val
        
        # Вычисляем сумму от k=0 до m-1: (ρ^k)/k!
        sum_part1 = sum([(rho**k) / np.math.factorial(k) for k in range(self.m)])
        
        # Вычисляем последнее слагаемое: (ρ^m)/(m!) * ρ/m/(1-ρ/m)
        if self.rho < 1:  # Проверяем условие существования стационарного режима
            sum_part2 = (rho**self.m) / np.math.factorial(self.m) * self.rho / (1 - self.rho)
            p0 = 1 / (sum_part1 + sum_part2)
        else:
            p0 = None  # Стационарный режим не существует
        
        return p0
    
    def performance_metrics(self):
        """
        Расчет и вывод выбранных показателей эффективности
        """
        print("\nРасчет показателей эффективности СМО:")
        
        # 1. Средний интервал времени между поступлением двух последовательных заявок
        print("\n1. Средний интервал времени между поступлением двух последовательных заявок:")
        print("Определение: Среднее время между прибытием двух последовательных заявок.")
        print(f"T_input = 1/λ = {1/self.lambda_val:.4f}")
        
        # 2. Средняя длительность обслуживания
        print("\n2. Средняя длительность обслуживания:")
        print("Определение: Среднее время обслуживания одной заявки одним каналом.")
        print(f"T_service = 1/μ = {1/self.mu_val:.4f}")
        
        # 3. Нагрузка системы
        print("\n3. Нагрузка системы:")
        print("Определение: Отношение интенсивности входящего потока к интенсивности обслуживания.")
        print(f"ρ = λ/μ = {self.lambda_val/self.mu_val:.4f}")
        
        # 4. Загрузка системы
        print("\n4. Загрузка системы:")
        print("Определение: Отношение нагрузки системы к числу каналов.")
        print(f"ψ = ρ/m = λ/(m*μ) = {self.rho:.4f}")
        
        p0 = self.calculate_p0()
        if p0 is None:
            print("\nСтационарный режим не существует, невозможно вычислить остальные показатели.")
            return
        
        # 5. Среднее число заявок в системе
        print("\n5. Среднее число заявок в системе:")
        print("Определение: Математическое ожидание числа заявок в системе.")
        
        rho = self.lambda_val / self.mu_val
        L_q = p0 * (rho**self.m) * self.rho / ((1 - self.rho)**2 * np.math.factorial(self.m))
        L_s = L_q + rho
        
        print(f"L = L_q + ρ = {L_s:.4f}")
        print(f"Где L_q - средняя длина очереди = {L_q:.4f}")
        print(f"Формула: L = ρ + P_0 * (ρ^m)/(m-1)! * m*ρ/((m-ρ)^2)")

def main():
    # Параметры СМО
    lambda_val = 5.0  # Интенсивность входящего потока заявок
    mu_val = 2.0      # Интенсивность обслуживания одним каналом
    m = 3             # Количество каналов
    
    # Создание и анализ СМО
    qsystem = QueueingSystem(lambda_val, mu_val, m)
    
    print(f"\nСМО с {m} каналами и бесконечной очередью")
    print(f"λ = {lambda_val} (интенсивность входящего потока)")
    print(f"μ = {mu_val} (интенсивность обслуживания)")
    print(f"ρ/m = {qsystem.rho:.4f} (загрузка системы)")
    
    # Построение графа
    qsystem.draw_graph()
    
    # Вывод системы дифференциальных уравнений
    qsystem.show_differential_equations()
    
    # Нахождение установившегося состояния
    qsystem.steady_state()
    
    # Расчет показателей эффективности
    qsystem.performance_metrics()

if __name__ == "__main__":
    main()
