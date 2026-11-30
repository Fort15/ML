import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector)

    order = np.argsort(x)
    x = x[order]
    y = y[order]

    mask = x[:-1] != x[1:]
    thresholds = ((x[:-1] + x[1:]) / 2)[mask]

    if thresholds.size == 0:
        return thresholds, np.array([]), None, None

    n = len(y)
    n_left = np.arange(1, n)[mask]
    n_right = n - n_left

    ones = np.cumsum(y == 1)
    ones_left = ones[:-1][mask]
    ones_right = ones[-1] - ones_left

    p1_left = ones_left / n_left
    p1_right = ones_right / n_right

    p0_left = 1 - p1_left
    p0_right = 1 - p1_right

    h_left = 1 - p1_left**2 - p0_left**2
    h_right = 1 - p1_right**2 - p0_right**2

    ginis = -(n_left / n) * h_left - (n_right / n) * h_right

    best = np.argmax(ginis)

    return thresholds, ginis, thresholds[best], ginis[best]

class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self._tree = {}
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)

        min_split = self.min_samples_split if self.min_samples_split is not None else 2
        min_leaf = self.min_samples_leaf if self.min_samples_leaf is not None else 1

        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if ((self.max_depth is not None and depth >= self.max_depth)
            or n < min_split or n < 2 * min_leaf):
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return


        feature_best, threshold_best, gini_best, split = None, None, None, None
        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}

            if feature_type == "real":
                feature_vector = sub_X[:, feature].astype(float)
            elif feature_type == "categorical":
                counts = Counter(sub_X[:, feature])
                clicks = Counter(sub_X[sub_y == 1, feature])
                ratio = {}
                for key, current_count in counts.items():
                    if key in clicks:
                        current_click = clicks[key]
                    else:
                        current_click = 0
                    ratio[key] = current_click / current_count
                sorted_categories = sorted(ratio, key=ratio.get)
                categories_map = dict(zip(sorted_categories, list(range(len(sorted_categories)))))

                feature_vector = np.array(list(map(lambda x: categories_map[x], sub_X[:, feature])))
            else:
                raise ValueError

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)

            if thresholds.size == 0:
                continue

            n_left = np.searchsorted(np.sort(feature_vector), thresholds, side="left")
            n_right = n - n_left

            valid = (n_left >= min_leaf) & (n_right >= min_leaf)

            if not np.any(valid):
                continue

            thresholds = thresholds[valid]
            ginis = ginis[valid]

            best = np.argmax(ginis)

            threshold = thresholds[best]
            gini = ginis[best]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                split = feature_vector < threshold

                if feature_type == "real":
                    threshold_best = threshold
                elif feature_type == "categorical":
                    threshold_best = list(map(lambda x: x[0],
                                              filter(lambda x: x[1] < threshold, categories_map.items())))
                else:
                    raise ValueError

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"

        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = threshold_best
        else:
            raise ValueError
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        if node["type"] == "terminal":
            return node["class"]

        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) < node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]

        if go_left:
            return self._predict_node(x, node["left_child"])

        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        self._tree = {}

        X = np.asarray(X, dtype=object)
        y = np.asarray(y)

        self.classes_ = np.unique(y)
        self._fit_node(X, y, self._tree)

        return self

    def predict(self, X):
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.array(predicted)
