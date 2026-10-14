"""BME1322 Assignment 2 —— Naive Bayes 统一协议模型。

本文件对应讲义「二、统一模型协议 → 2.1 Naive Bayes」：
类名 ``NaiveBayesClassifier``、构造签名 ``__init__(self, alpha: float = 1.0)``、
``fit(X, y) -> self``、``predict(X) -> np.ndarray`` 均按协议实现，评测程序可直接
``from naive_bayes import NaiveBayesClassifier`` 加载。

设计要点
--------
1. **概率建模完全自实现**：先验 ``P(y)``、类条件似然 ``P(x_j | y)`` 的计数、
   拉普拉斯平滑、对数概率预测全部由本文件完成；没有调用
   ``sklearn.naive_bayes`` 或任何第三方贝叶斯实现。
2. **朴素假设**：在类别 ``y`` 给定后，784 个像素特征条件独立，因此

       P(y | X) ∝ P(y) · Π_{j=1}^{784} P(x_j | y)          （讲义 1.1 节公式）

3. **对数概率**：784 项连乘会下溢，故实际打分使用

       score(c) = log P(y=c) + Σ_j log P(x_j | y=c)

   再取 ``argmax_c score(c)``。
4. **平滑**：所有计数都加 ``alpha``（默认 1.0，即 Laplace / add-one smoothing），
   保证任何一个在训练某个类别下从未出现的像素取值也不会把整条连乘变成 0。

三种似然族（同一协议下的可选变体）
----------------------------------
讲义 4.1 节允许「二值化 / 归一化 / 离散化」等预处理。本实现把三种常见变体都
内置，通过实例属性切换（**不改变协议要求的构造签名**）：

``likelihood="discrete"``（默认）
    把像素灰度切成 ``n_bins`` 个灰度档（默认 8 档，均匀划分 0–255），
    当作取值为有限集合的类别变量

        P(x_j = v | y=c) = (N_{cjv} + α) / (N_c + Bα)

    这是训练集交叉验证里表现最好的变体（见报告 4.1 节）。

``likelihood="bernoulli"``
    先二值化 ``b_j = 1[x_j > binarize_threshold]``，用伯努利模型

        P(x_j | y=c) = θ_{cj}^{b_j} · (1-θ_{cj})^{1-b_j},
        θ_{cj} = (N_{cj} + α) / (N_c + 2α)

    其中 ``N_{cj}`` 是类别 c 下第 j 个像素为「墨」的样本数。
    适合 MNIST 这类背景占绝大多数、前景为稀疏笔画的图像。

``likelihood="multinomial"``
    把像素灰度当作「词频」，用多项式模型

        P(X | y=c) = Π_j θ_{cj}^{x_j},
        θ_{cj} = (S_{cj} + α) / (S_c + 784α),  S_{cj} = Σ_{i:y=c} x_ij

    预测时省略与类别无关的多项式系数。

用法::

    from naive_bayes import NaiveBayesClassifier
    clf = NaiveBayesClassifier(alpha=1.0).fit(X_train, y_train)   # X: (n, 784)
    y_pred = clf.predict(X_test)
    proba  = clf.predict_proba(X_test)          # (n, n_classes)，行和为 1
"""

from __future__ import annotations

import numpy as np

__all__ = ["NaiveBayesClassifier"]

#: 平滑系数的下界。``alpha=0`` 会让零计数产生 ``log(0) = -inf``，
#: 因此内部钳制到一个极小正数；协议默认值 1.0 不受影响。
_ALPHA_FLOOR = 1e-12

#: 支持的似然族。
_LIKELIHOODS = ("bernoulli", "multinomial", "discrete")


class NaiveBayesClassifier:
    """Naive Bayes Protocol v1 —— 课程评测程序将按此接口加载并调用你的模型。"""

    # ------------------------------------------------------------------
    # 类级默认超参数。
    # 这些属性可在实例上覆盖（例如做变体对比实验），因此协议要求的
    # ``__init__(self, alpha: float = 1.0)`` 签名保持不变。
    # ------------------------------------------------------------------

    #: 似然族，见模块文档字符串。
    #: 默认取 ``discrete``：训练集 5 折交叉验证中它优于伯努利与多项式变体
    #: （见 ``experiments/run_nb_selection.py`` 与报告 2.1 节表 2.1）。
    likelihood: str = "discrete"

    #: 伯努利变体的二值化阈值：``x_j > threshold`` 记为 1。
    binarize_threshold: float = 128.0

    #: 离散化变体的灰度档数量（讲义 4.1 节的「若干灰度档」）。
    #: 8 档在交叉验证中最好；继续增加档位收益消失，而 CPT 会变得更稀疏。
    n_bins: int = 8

    #: 离散化区间的上界；灰度理论范围为 0–255。
    value_range: tuple = (0.0, 255.0)

    def __init__(self, alpha: float = 1.0):
        """
        :param alpha: 平滑系数。默认为 1.0，对应 Laplace smoothing。
        """
        if alpha is None:
            raise ValueError("alpha 不能为 None")
        alpha = float(alpha)
        if not np.isfinite(alpha):
            raise ValueError(f"alpha 必须是有限数，收到 {alpha!r}")
        if alpha < 0.0:
            raise ValueError(f"alpha 必须非负，收到 {alpha!r}")
        self.alpha = alpha

        # 拟合后会写入的属性
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.class_count_: np.ndarray | None = None
        self.bin_edges_: np.ndarray | None = None
        self.likelihood_: str | None = None
        # 伯努利变体专用的缓存项（fit 时写入）
        self.feature_log_prob_neg_: np.ndarray | None = None
        self._log_not_theta_sum_: np.ndarray | None = None

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    @staticmethod
    def _as_2d(X, *, as_float: bool = True) -> np.ndarray:
        """把输入统一成 ``(n_samples, n_features)`` 的二维数组（不修改入参）。

        ``as_float=False`` 时保留原始 dtype：二值化只需比较、离散化只需
        ``np.digitize``，都不需要先复制一份 float64 —— 对 60,000×784 的输入，
        这一份复制就是 376 MB。
        """
        arr = np.asarray(X)
        if arr.ndim == 3:
            # 兼容 (n, 28, 28) 的原始图像张量；协议约定传入的是 (n, 784)。
            arr = arr.reshape(arr.shape[0], -1)
        if arr.ndim != 2:
            raise ValueError(f"X 必须是二维数组 (n_samples, n_features)，收到 shape={arr.shape}")
        if arr.shape[0] == 0:
            raise ValueError("X 不能为空")
        if as_float and arr.dtype != np.float64:
            arr = arr.astype(np.float64)          # 总是产生新数组，入参不会被就地修改
        return arr

    def _alpha(self) -> float:
        """返回实际参与计算的平滑系数（下界保护）。"""
        return max(float(self.alpha), _ALPHA_FLOOR)

    def _check_likelihood(self) -> str:
        name = str(self.likelihood).lower()
        if name not in _LIKELIHOODS:
            raise ValueError(f"likelihood 必须是 {_LIKELIHOODS} 之一，收到 {self.likelihood!r}")
        return name

    def _bin_edges(self) -> np.ndarray:
        """离散化变体的档位分界点（不含两端），长度 ``n_bins - 1``。"""
        lo, hi = float(self.value_range[0]), float(self.value_range[1])
        n_bins = int(self.n_bins)
        if n_bins < 2:
            raise ValueError(f"n_bins 至少为 2，收到 {n_bins}")
        return lo + (hi - lo) * np.arange(1, n_bins, dtype=np.float64) / n_bins

    @staticmethod
    def _log_softmax(scores: np.ndarray) -> np.ndarray:
        """按行做稳定的 log-softmax（减最大值后再取指数，避免上溢）。"""
        mx = np.max(scores, axis=1, keepdims=True)
        shifted = scores - mx
        return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))

    def _digitize_grid(self, X: np.ndarray) -> np.ndarray:
        """把灰度矩阵离散成 ``int32`` 档位矩阵。

        ``np.digitize`` 的输出永远是 ``intp``（64 位平台上即 int64）；
        对 60,000×784 的输入，一次调用会产生 376 MB 的中间数组，再叠一次
        ``clip`` 就又多一份。这里改成**分块 + 就地 clip**，峰值临时内存从
        约 750 MB 降到几十 MB。
        """
        edges = self.bin_edges_
        n_bins = int(self.n_bins)
        out = np.empty(X.shape, dtype=np.int32)
        width = max(int(X.shape[1]), 1)
        step = max(1, (4 << 20) // width)          # 每块约 400 万个元素
        if X.shape[0] <= step:
            np.clip(np.digitize(X, edges), 0, n_bins - 1, out=out)
            return out
        for s in range(0, X.shape[0], step):
            e = min(s + step, X.shape[0])
            np.clip(np.digitize(X[s:e], edges), 0, n_bins - 1, out=out[s:e])
        return out

    def _design(self, X: np.ndarray) -> np.ndarray:
        """按当前似然族把原始像素矩阵转成打分所需的「设计矩阵」。

        - bernoulli  : 0/1 指示矩阵
        - multinomial: 原始灰度（当作计数）
        - discrete   : 灰度档编号（整数，范围 0..n_bins-1）
        """
        name = self.likelihood_
        if name == "bernoulli":
            return (X > float(self.binarize_threshold)).astype(np.float64)
        if name == "multinomial":
            return X
        # discrete：分块离散化，int32 足够（n_features*n_bins 远小于 2^31）
        return self._digitize_grid(X)

    # ------------------------------------------------------------------
    # 协议接口
    # ------------------------------------------------------------------

    def fit(self, X, y):
        """
        使用训练数据训练模型。

        :param X: shape 为 (n_samples, 784) 的图像特征矩阵。
        :param y: shape 为 (n_samples,) 的数字标签，取值为 0–9。
        :return: 返回 self。
        """
        name = self._check_likelihood()
        X = self._as_2d(X, as_float=(name == "multinomial"))
        y = np.asarray(y).ravel()
        if y.shape[0] != X.shape[0]:
            raise ValueError(f"X 与 y 的样本数不一致：{X.shape[0]} vs {y.shape[0]}")

        self.likelihood_ = name
        self.n_features_in_ = int(X.shape[1])
        self.n_samples_seen_ = int(X.shape[0])

        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n_classes = int(self.classes_.size)
        n_features = self.n_features_in_
        alpha = self._alpha()

        # 先验计数 N_c 与其对数
        self.class_count_ = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        n_total = float(self.class_count_.sum())
        self.class_log_prior_ = np.log(
            (self.class_count_ + alpha) / (n_total + alpha * n_classes)
        )

        # 每个类别的样本指示矩阵（n_samples, n_classes）：用于按类聚合计数
        class_mask = np.zeros((X.shape[0], n_classes), dtype=np.float64)
        class_mask[np.arange(X.shape[0]), y_idx] = 1.0

        # 先确定离散化档位（discrete 变体需要），再一次性构造设计矩阵
        self.bin_edges_ = self._bin_edges() if name == "discrete" else None
        design = self._design(X)

        if name == "bernoulli":
            # N_{cj}: 类别 c 下第 j 个像素为「墨」的样本数
            count = class_mask.T @ design                       # (n_classes, n_features)
            theta = (count + alpha) / (self.class_count_[:, None] + 2.0 * alpha)
            log_theta = np.log(theta)
            log_not_theta = np.log1p(-theta)
            # 直接存 log θ 与 log(1-θ)，预测时用矩阵乘法
            self.feature_log_prob_ = log_theta
            self.feature_log_prob_neg_ = log_not_theta
            self._log_not_theta_sum_ = log_not_theta.sum(axis=1)

        elif name == "multinomial":
            # S_{cj} = Σ_{i: y=c} x_ij
            count = class_mask.T @ design                       # (n_classes, n_features)
            total = count.sum(axis=1, keepdims=True)
            theta = (count + alpha) / (total + alpha * n_features)
            self.feature_log_prob_ = np.log(theta)

        else:  # discrete
            n_bins = int(self.n_bins)
            feat_off = (np.arange(n_features, dtype=np.int32) * n_bins)
            self.feature_log_prob_ = np.empty((n_classes, n_features, n_bins), dtype=np.float64)
            for c in range(n_classes):
                # 只在本类别的子集上做「特征偏移」，避免为全量样本再造一个 (n, 784) 索引表
                sub = design[class_mask[:, c] > 0]                  # (n_c, n_features) int32
                sel = (sub + feat_off[None, :]).ravel()
                count = np.bincount(sel, minlength=n_features * n_bins)
                count = count.reshape(n_features, n_bins).astype(np.float64)
                theta = (count + alpha) / (self.class_count_[c] + alpha * n_bins)
                self.feature_log_prob_[c] = np.log(theta)

        return self

    def predict_log_joint(self, X) -> np.ndarray:
        """返回未归一化的对数联合概率 ``log P(y=c) + log P(X | y=c)``，shape ``(n, n_classes)``。"""
        if self.classes_ is None:
            raise RuntimeError("模型尚未 fit，请先调用 fit(X, y)")
        X = self._as_2d(X, as_float=(self.likelihood_ == "multinomial"))
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"特征维度不匹配：模型训练时为 {self.n_features_in_}，预测输入为 {X.shape[1]}"
            )
        design = self._design(X)

        if self.likelihood_ == "bernoulli":
            # Σ_j [ b_j·log θ + (1-b_j)·log(1-θ) ]
            #   = Σ_j log(1-θ) + Σ_j b_j·[log θ - log(1-θ)]
            log_odds = self.feature_log_prob_ - self.feature_log_prob_neg_   # (C, F)
            scores = design @ log_odds.T + self._log_not_theta_sum_[None, :]
        elif self.likelihood_ == "multinomial":
            scores = design @ self.feature_log_prob_.T
        else:
            n_features = self.n_features_in_
            n_bins = int(self.n_bins)
            feat_off = np.arange(n_features, dtype=np.int32) * n_bins
            scores = np.empty((X.shape[0], self.classes_.size), dtype=np.float64)
            for c in range(self.classes_.size):
                # 平铺索引一次性取出 log θ_{c, j, bin_ij}，再对特征求和
                scores[:, c] = self.feature_log_prob_[c].ravel()[design + feat_off].sum(axis=1)

        return scores + self.class_log_prior_[None, :]

    def predict(self, X):
        """
        预测输入图像的数字类别。

        :param X: shape 为 (n_samples, 784) 的图像特征矩阵。
        :return: shape 为 (n_samples,) 的预测标签数组。
            dtype 与 ``fit`` 时传入的 ``y`` 一致（例如训练标签是 ``uint8``，
            返回的也是 ``uint8``），因为标签取值直接来自 ``np.unique(y)``。
        """
        log_joint = self.predict_log_joint(X)
        best = np.argmax(log_joint, axis=1)
        return self.classes_[best]

    def predict_proba(self, X):
        """返回每个类别对应的归一化后验概率，shape ``(n_samples, n_classes)``，行和为 1。"""
        log_joint = self.predict_log_joint(X)
        return np.exp(self._log_softmax(log_joint))

    def predict_log_proba(self, X):
        """返回归一化后验的对数，shape ``(n_samples, n_classes)``。"""
        return self._log_softmax(self.predict_log_joint(X))

    # ------------------------------------------------------------------
    # 便于报告与调试
    # ------------------------------------------------------------------

    def describe(self) -> dict:
        """返回模型的关键超参数与形状信息（用于实验记录）。"""
        return {
            "model": "NaiveBayesClassifier",
            "likelihood": self.likelihood_,
            "alpha": self.alpha,
            "binarize_threshold": self.binarize_threshold if self.likelihood_ == "bernoulli" else None,
            "n_bins": int(self.n_bins) if self.likelihood_ == "discrete" else None,
            "n_features_in_": self.n_features_in_,
            "n_samples_seen_": self.n_samples_seen_,
            "classes_": None if self.classes_ is None else self.classes_.tolist(),
        }
