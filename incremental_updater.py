import os
import pickle
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from collections import deque
import random

class IncrementalUpdater:
    """
    增量学习更新器，支持记忆缓冲重放和批次触发更新。
    可同时服务于多个目标变量（抗压、抗折、劈裂抗拉），每个目标独立实例化。
    """
    def __init__(self, model_path, buffer_size=200, update_threshold=50,
                 history_db_path=None, cat_features=None,
                 learning_rate=0.03, iterations=100):
        """
        :param model_path: 当前模型文件路径（支持.cbm或.pkl）
        :param buffer_size: 记忆缓冲池最大容量
        :param update_threshold: 缓冲池累积达到该数量时触发更新
        :param history_db_path: 历史全量数据库路径（.csv或.xlsx），用于抽取旧样本防遗忘
        :param cat_features: CatBoost类别特征索引或名称列表
        :param learning_rate: 增量微调时的学习率
        :param iterations: 增量微调时新增的树的数量
        """
        self.model_path = model_path
        self.buffer_size = buffer_size
        self.update_threshold = update_threshold
        self.cat_features = cat_features if cat_features else []
        self.lr = learning_rate
        self.iterations = iterations

        # 缓冲池（双端队列，自动丢弃最旧样本）
        self.buffer = deque(maxlen=buffer_size)

        # 加载历史数据库（用于抽取旧样本）
        self.history_df = None
        if history_db_path and os.path.exists(history_db_path):
            if history_db_path.endswith('.csv'):
                self.history_df = pd.read_csv(history_db_path)
            elif history_db_path.endswith('.xlsx'):
                self.history_df = pd.read_excel(history_db_path)
            else:
                raise ValueError("历史数据库格式需为.csv或.xlsx")

        # 加载当前模型
        self.model = self._load_model(model_path)

    def _load_model(self, path):
        """加载CatBoost模型"""
        if path.endswith('.cbm'):
            model = CatBoostRegressor()
            model.load_model(path)
            return model
        elif path.endswith('.pkl'):
            with open(path, 'rb') as f:
                return pickle.load(f)
        else:
            raise ValueError("模型文件格式需为.cbm或.pkl")

    def _save_model(self, path, model):
        """保存模型"""
        if path.endswith('.cbm'):
            model.save_model(path)
        elif path.endswith('.pkl'):
            with open(path, 'wb') as f:
                pickle.dump(model, f)
        else:
            raise ValueError("模型文件格式需为.cbm或.pkl")

    def _sample_old_data(self, n_samples, target_col):
        """
        从历史数据库中随机抽取n_samples个旧样本（防止遗忘）
        :param target_col: 目标列名（如'CS'、'FS'、'SS'）
        """
        if self.history_df is None or len(self.history_df) == 0:
            return None, None
        # 随机抽样
        sample_df = self.history_df.sample(n=min(n_samples, len(self.history_df)), replace=False)
        # 动态提取特征和目标
        X_old = sample_df.drop(columns=[target_col], errors='ignore')
        y_old = sample_df[target_col]
        return X_old, y_old

    def add_data(self, new_data: pd.DataFrame, target_col='CS'):
        """
        将新数据加入缓冲池，并检查是否触发更新。
        :param new_data: 包含特征和目标的新样本（单条或多条）
        :param target_col: 目标列名
        """
        # 统一转换为DataFrame
        if isinstance(new_data, pd.Series):
            new_data = new_data.to_frame().T
        # 逐条加入缓冲池
        for _, row in new_data.iterrows():
            self.buffer.append(row)

        # 若缓冲池达到阈值，触发更新
        if len(self.buffer) >= self.update_threshold:
            self._update_model(target_col)

    def _update_model(self, target_col):
        """
        执行增量更新：混合新数据和旧数据，使用init_model继续训练
        """
        print(f"[增量更新] 缓冲池已满({len(self.buffer)}条)，开始模型微调...")

        # 1. 准备新数据集
        new_df = pd.DataFrame(self.buffer).reset_index(drop=True)
        X_new = new_df.drop(columns=[target_col], errors='ignore')
        y_new = new_df[target_col]

        # 2. 抽取等量的旧数据（若历史数据库存在）
        n_old = min(len(new_df), len(self.history_df) if self.history_df is not None else 0)
        X_old, y_old = None, None
        if n_old > 0 and self.history_df is not None:
            X_old, y_old = self._sample_old_data(n_old, target_col)

        # 3. 合并新旧数据
        if X_old is not None:
            X_train = pd.concat([X_old, X_new], ignore_index=True)
            y_train = pd.concat([y_old, y_new], ignore_index=True)
        else:
            X_train = X_new
            y_train = y_new

        # 4. 使用CatBoost的init_model进行增量训练
        try:
            # 创建新模型实例
            new_model = CatBoostRegressor(
                iterations=self.iterations,
                learning_rate=self.lr,
                cat_features=self.cat_features,
                verbose=False,
                random_seed=42
            )
            # 保存当前模型为临时cbm文件（init_model需要cbm格式）
            temp_cbm = "temp_init_model.cbm"
            self.model.save_model(temp_cbm)

            # 使用init_model进行增量训练
            new_model.fit(
                X_train, y_train,
                init_model=temp_cbm,
                cat_features=self.cat_features,
                verbose=False
            )
            os.remove(temp_cbm)  # 删除临时文件

            # 更新模型
            self.model = new_model
            self._save_model(self.model_path, new_model)

            # 清空缓冲池
            self.buffer.clear()

            # 更新历史数据库（追加新数据）
            if self.history_df is not None:
                self.history_df = pd.concat([self.history_df, new_df], ignore_index=True)
                # 注意：此处未自动保存历史数据库，可外部调用保存

            print(f"[增量更新] 模型更新完成，已保存至 {self.model_path}")

        except Exception as e:
            print(f"[增量更新] 出错：{e}，保留原模型")

    def predict(self, X):
        """使用当前模型预测"""
        return self.model.predict(X)

    def get_model(self):
        """返回当前模型对象"""
        return self.model

    def save_history(self, path):
        """手动保存当前历史数据库（可选）"""
        if self.history_df is not None:
            if path.endswith('.csv'):
                self.history_df.to_csv(path, index=False)
            elif path.endswith('.xlsx'):
                self.history_df.to_excel(path, index=False)
            else:
                raise ValueError("保存路径格式需为.csv或.xlsx")