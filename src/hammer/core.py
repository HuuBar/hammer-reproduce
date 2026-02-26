"""
HAMMER: Hamiltonian Curiosity Augmented LLM Reinforcement
核心实现模块
"""

import torch
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
import networkx as nx
from scipy.spatial.distance import pdist, squareform


@dataclass
class Sample:
    """训练样本"""
    id: int
    question: str
    answer: str
    embedding: Optional[np.ndarray] = None
    difficulty: Optional[float] = None
    
    def __hash__(self):
        return hash(self.id)


class SemanticEmbedder:
    """语义嵌入模块"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.model.eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()
    
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """编码文本为语义向量"""
        with torch.no_grad():
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True
            )
        return embeddings
    
    def encode_samples(self, samples: List[Sample], batch_size: int = 32) -> None:
        """为样本计算嵌入并存储"""
        texts = [s.question for s in samples]
        embeddings = self.encode(texts, batch_size)
        for sample, emb in zip(samples, embeddings):
            sample.embedding = emb


class DiversityCalculator:
    """多样性指标计算"""
    
    def __init__(self, metric: str = "cosine"):
        self.metric = metric
    
    def compute_distance_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """计算样本间距离矩阵"""
        if self.metric == "cosine":
            # 余弦距离 = 1 - 余弦相似度
            similarity = cosine_similarity(embeddings)
            distance = 1 - similarity
        elif self.metric == "euclidean":
            distance = euclidean_distances(embeddings)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
        
        return distance
    
    def compute_diversity_score(self, samples: List[Sample]) -> float:
        """计算样本集的多样性分数"""
        if len(samples) < 2:
            return 0.0
        
        embeddings = np.stack([s.embedding for s in samples])
        distance_matrix = self.compute_distance_matrix(embeddings)
        
        # 使用平均距离作为多样性指标
        # 只计算上三角（避免重复）
        upper_tri = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
        return float(np.mean(upper_tri))


class HamiltonianPathSolver:
    """哈密顿路径求解器"""
    
    def __init__(self, algorithm: str = "greedy"):
        self.algorithm = algorithm
    
    def solve(self, distance_matrix: np.ndarray) -> List[int]:
        """
        求解近似最小哈密顿路径
        返回: 样本索引的排序列表
        """
        if self.algorithm == "greedy":
            return self._greedy_tsp(distance_matrix)
        elif self.algorithm == "nearest_neighbor":
            return self._nearest_neighbor(distance_matrix)
        elif self.algorithm == "tsp_approx":
            return self._tsp_approximation(distance_matrix)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
    
    def _greedy_tsp(self, distance_matrix: np.ndarray) -> List[int]:
        """
        贪心算法求解 TSP
        目标：最大化相邻样本的距离（多样性）
        实际上论文是最小化距离，但这里为了多样性应该最大化
        """
        n = len(distance_matrix)
        unvisited = set(range(n))
        
        # 从随机起点开始
        current = np.random.choice(n)
        path = [current]
        unvisited.remove(current)
        
        while unvisited:
            # 选择距离最远的未访问节点（最大化多样性）
            distances = distance_matrix[current, list(unvisited)]
            next_node = list(unvisited)[np.argmax(distances)]
            
            path.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        
        return path
    
    def _nearest_neighbor(self, distance_matrix: np.ndarray) -> List[int]:
        """
        最近邻算法（用于对比：最小化距离）
        """
        n = len(distance_matrix)
        unvisited = set(range(n))
        
        current = np.random.choice(n)
        path = [current]
        unvisited.remove(current)
        
        while unvisited:
            # 选择距离最近的未访问节点
            distances = distance_matrix[current, list(unvisited)]
            next_node = list(unvisited)[np.argmin(distances)]
            
            path.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        
        return path
    
    def _tsp_approximation(self, distance_matrix: np.ndarray) -> List[int]:
        """
        使用 NetworkX 的 TSP 近似算法
        """
        n = len(distance_matrix)
        G = nx.complete_graph(n)
        
        # 设置边权重
        for i in range(n):
            for j in range(i+1, n):
                G[i][j]['weight'] = distance_matrix[i, j]
        
        # 使用 Christofides 算法（近似比 1.5）
        try:
            cycle = nx.approximation.traveling_salesman_problem(
                G, weight='weight', cycle=False
            )
            return cycle
        except:
            # 如果失败，回退到贪心算法
            return self._greedy_tsp(distance_matrix)


class HAMMERScheduler:
    """HAMMER 样本调度器"""
    
    def __init__(
        self,
        embedder: SemanticEmbedder,
        diversity_calc: DiversityCalculator,
        path_solver: HamiltonianPathSolver,
        reorder_frequency: int = 100
    ):
        self.embedder = embedder
        self.diversity_calc = diversity_calc
        self.path_solver = path_solver
        self.reorder_frequency = reorder_frequency
        self.step_count = 0
        self.current_order = None
    
    def compute_embeddings(self, samples: List[Sample]) -> None:
        """计算所有样本的嵌入"""
        self.embedder.encode_samples(samples)
    
    def schedule(self, samples: List[Sample], step: int) -> List[Sample]:
        """
        对样本进行排序
        
        Args:
            samples: 训练样本列表
            step: 当前训练步数
            
        Returns:
            排序后的样本列表
        """
        # 检查是否需要重新排序
        if self.current_order is None or step % self.reorder_frequency == 0:
            # 确保有嵌入
            if samples[0].embedding is None:
                self.compute_embeddings(samples)
            
            # 计算距离矩阵
            embeddings = np.stack([s.embedding for s in samples])
            distance_matrix = self.diversity_calc.compute_distance_matrix(embeddings)
            
            # 求解哈密顿路径
            order = self.path_solver.solve(distance_matrix)
            self.current_order = order
            
            # 计算多样性分数（用于日志）
            diversity_score = self.diversity_calc.compute_diversity_score(
                [samples[i] for i in order[:10]]  # 取前10个计算
            )
            print(f"Step {step}: Reordered {len(samples)} samples, "
                  f"diversity score: {diversity_score:.4f}")
        
        # 返回排序后的样本
        return [samples[i] for i in self.current_order]


class DifficultyScheduler:
    """基于难度的样本调度器（用于对比实验）"""
    
    def __init__(self, estimator: str = "length"):
        self.estimator = estimator
    
    def estimate_difficulty(self, sample: Sample) -> float:
        """估计样本难度"""
        if self.estimator == "length":
            # 简单启发式：问题长度
            return len(sample.question)
        elif self.estimator == "answer_length":
            # 答案长度
            return len(sample.answer)
        else:
            return 0.0
    
    def schedule(self, samples: List[Sample], step: int = 0) -> List[Sample]:
        """按难度排序（简单到困难）"""
        for sample in samples:
            sample.difficulty = self.estimate_difficulty(sample)
        
        return sorted(samples, key=lambda s: s.difficulty)


class RandomScheduler:
    """随机调度器（基线）"""
    
    def schedule(self, samples: List[Sample], step: int = 0) -> List[Sample]:
        """随机打乱"""
        import random
        shuffled = samples.copy()
        random.shuffle(shuffled)
        return shuffled
