import os
import time
import math
from collections import defaultdict
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from surprise import Dataset, Reader, SVD, NMF, KNNBasic, KNNWithMeans, KNNBaseline, BaselineOnly
from surprise import accuracy


def print_eda_stats(file_path):
    """Вывод точных характеристик датасета MovieLens 100K."""
    df = pd.read_csv(
        file_path,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
        dtype={"user_id": int, "item_id": int, "rating": float, "timestamp": int},
    )
    n_ratings = len(df)
    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    density = n_ratings / (n_users * n_items)
    sparsity = 1.0 - density

    user_counts = df["user_id"].value_counts()
    item_counts = df["item_id"].value_counts().sort_values(ascending=False)
    top_15_n = int(round(0.15 * n_items))
    top_15_share = (item_counts.iloc[:top_15_n].sum() / n_ratings) * 100

    cum_share = item_counts.cumsum() / n_ratings
    n_items_60 = int((cum_share <= 0.60).sum() + 1)
    pct_items_60 = (n_items_60 / n_items) * 100

    pct_4_5 = (df["rating"] >= 4).mean() * 100
    pct_1_2 = (df["rating"] <= 2).mean() * 100

    print("\n[1/5] ХАРАКТЕРИСТИКИ ДАТАСЕТА (EDA)")
    print(f"Оценок: {n_ratings}, Пользователей: {n_users}, Объектов: {n_items}")
    print(f"Плотность: {density * 100:.2f}%, Разреженность: {sparsity * 100:.2f}%")
    print(f"Средний рейтинг: {df['rating'].mean():.4f}")
    print(f"Оценок на пользователя: min={user_counts.min()}, median={user_counts.median():.0f}, max={user_counts.max()}")
    print(f"Доля оценок 4 и 5: {pct_4_5:.2f}%; доля оценок 1 и 2: {pct_1_2:.2f}%")
    print(f"Топ-15% объектов ({top_15_n} из {n_items}) аккумулируют {top_15_share:.2f}% оценок")
    print(f"60% оценок приходятся на {n_items_60} объектов ({pct_items_60:.2f}% каталога)")


def _knn_weighted_mean(S, r_vec, k, min_k, global_mean, b_target=None, b_neighbors=None):
    """
    Векторный расчет взвешенного среднего по top-k положительным соседям.
    Если заданы b_target и b_neighbors, вычисляет предсказание с вычитанием смещений
    (KNNWithMeans / KNNBaseline).
    """
    m = S.shape[0]
    if m == 0:
        return np.full(S.shape[1], global_mean, dtype=np.float64)

    S_pos = np.where(S > 0, S, 0.0)
    if m > k:
        part_idx = np.argpartition(S_pos, -k, axis=0)[-k:, :]
        cols = np.arange(S.shape[1])[None, :]
        S_top = S_pos[part_idx, cols]
        r_top = r_vec[part_idx]
        b_nb_top = b_neighbors[part_idx] if b_neighbors is not None else None
    else:
        S_top = S_pos
        r_top = r_vec[:, None]
        b_nb_top = b_neighbors[:, None] if b_neighbors is not None else None

    cnt = (S_top > 0).sum(axis=0)
    denom = S_top.sum(axis=0)
    if b_target is not None and b_nb_top is not None:
        num = (S_top * (r_top - b_nb_top)).sum(axis=0)
        out = b_target.copy()
        valid = (cnt >= min_k) & (denom > 0)
        out[valid] = b_target[valid] + num[valid] / denom[valid]
    else:
        num = (S_top * r_top).sum(axis=0)
        out = np.full(S.shape[1], global_mean, dtype=np.float64)
        valid = (cnt >= min_k) & (denom > 0)
        out[valid] = num[valid] / denom[valid]
    return out


def predict_full_matrix(model, trainset):
    """Матричное вычисление прогнозов для всех пар (u_inner, i_inner) из trainset."""
    n_u = trainset.n_users
    n_i = trainset.n_items

    if isinstance(model, BaselineOnly):
        return trainset.global_mean + model.bu[:, None] + model.bi[None, :]

    if isinstance(model, SVD):
        return trainset.global_mean + model.bu[:, None] + model.bi[None, :] + model.pu @ model.qi.T

    if isinstance(model, NMF):
        return model.pu @ model.qi.T

    if isinstance(model, (KNNBasic, KNNWithMeans, KNNBaseline)):
        sim = model.sim.copy()
        np.fill_diagonal(sim, 0.0)
        k = model.k
        min_k = model.min_k
        global_mean = trainset.global_mean
        scores = np.full((n_u, n_i), global_mean, dtype=np.float64)
        user_based = model.sim_options.get("user_based", True)

        if user_based:
            for i, ir_list in trainset.ir.items():
                if not ir_list:
                    continue
                u_idx = np.array([u for u, _ in ir_list], dtype=np.int32)
                r_vec = np.array([r for _, r in ir_list], dtype=np.float64)
                S = sim[u_idx, :]
                if isinstance(model, KNNWithMeans):
                    b_t = model.means
                    b_nb = model.means[u_idx]
                    scores[:, i] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean, b_t, b_nb)
                elif isinstance(model, KNNBaseline):
                    b_all = global_mean + model.bu + model.bi[i]
                    scores[:, i] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean, b_all, b_all[u_idx])
                else:
                    scores[:, i] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean)
            return scores
        else:
            for u, ur_list in trainset.ur.items():
                if not ur_list:
                    continue
                i_idx = np.array([i for i, _ in ur_list], dtype=np.int32)
                r_vec = np.array([r for _, r in ur_list], dtype=np.float64)
                S = sim[i_idx, :]
                if isinstance(model, KNNWithMeans):
                    b_t = model.means
                    b_nb = model.means[i_idx]
                    scores[u, :] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean, b_t, b_nb)
                elif isinstance(model, KNNBaseline):
                    b_all = global_mean + model.bu[u] + model.bi
                    scores[u, :] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean, b_all, b_all[i_idx])
                else:
                    scores[u, :] = _knn_weighted_mean(S, r_vec, k, min_k, global_mean)
            return scores

    raise ValueError(f"Unsupported model type: {type(model)}")


def evaluate_top_k_full_catalog(model, trainset, testset, k=10, threshold=4.0):
    """
    Расчет Precision@K, Recall@K, NDCG@K, покрытия каталога и средней популярности
    рекомендуемых объектов по полноценной рекомендательной выдаче.
    """
    test_relevant = defaultdict(set)
    for uid, iid, true_r in testset:
        if true_r >= threshold:
            try:
                i_inner = trainset.to_inner_iid(iid)
                test_relevant[uid].add(i_inner)
            except ValueError:
                pass

    item_pop = {i: len(ir) for i, ir in trainset.ir.items()}
    score_matrix = predict_full_matrix(model, trainset)

    precisions, recalls, ndcgs, avg_pops = [], [], [], []
    recommended_items = set()

    for uid, rel_items in test_relevant.items():
        if not rel_items:
            continue
        try:
            u_inner = trainset.to_inner_uid(uid)
        except ValueError:
            continue

        user_scores = score_matrix[u_inner].copy()
        for j, _ in trainset.ur[u_inner]:
            user_scores[j] = -np.inf

        top_k = np.argpartition(user_scores, -k)[-k:]
        top_k = top_k[np.argsort(user_scores[top_k])[::-1]]

        recommended_items.update(top_k.tolist())
        avg_pops.append(np.mean([item_pop.get(idx, 0) for idx in top_k]))

        hits = sum(1 for idx in top_k if idx in rel_items)
        precisions.append(hits / k)
        recalls.append(hits / len(rel_items))

        dcg = sum(
            1.0 / math.log2(rank + 2)
            for rank, idx in enumerate(top_k)
            if idx in rel_items
        )
        idcg = sum(1.0 / math.log2(rank + 2) for rank in range(min(len(rel_items), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    coverage = len(recommended_items) / trainset.n_items
    return (
        float(np.mean(precisions)),
        float(np.mean(recalls)),
        float(np.mean(ndcgs)),
        float(coverage),
        float(np.mean(avg_pops)),
    )


def run_cv_experiment(data, raw_ratings, folds, models_factory):
    """Запуск 5-блочной стратифицированной CV для заданного словаря моделей."""
    results = []
    for name, make_model in models_factory.items():
        print(f"  -> {name}...", flush=True)
        rmse_l, mae_l, p_l, r_l, ndcg_l, cov_l, pop_l = [], [], [], [], [], [], []
        fit_t, rec_t = [], []

        for train_idx, test_idx in folds:
            trainset = data.construct_trainset([raw_ratings[i] for i in train_idx])
            testset = data.construct_testset([raw_ratings[i] for i in test_idx])
            model = make_model()

            t0 = time.time()
            model.fit(trainset)
            fit_t.append(time.time() - t0)

            preds = model.test(testset)
            rmse_l.append(accuracy.rmse(preds, verbose=False))
            mae_l.append(accuracy.mae(preds, verbose=False))

            t1 = time.time()
            p, r, ndcg, cov, avg_pop = evaluate_top_k_full_catalog(model, trainset, testset, k=10, threshold=4.0)
            rec_t.append(time.time() - t1)

            p_l.append(p)
            r_l.append(r)
            ndcg_l.append(ndcg)
            cov_l.append(cov)
            pop_l.append(avg_pop)

        results.append({
            "Алгоритм": name,
            "RMSE_mean": round(float(np.mean(rmse_l)), 4),
            "RMSE_std": round(float(np.std(rmse_l, ddof=1)), 4),
            "MAE_mean": round(float(np.mean(mae_l)), 4),
            "MAE_std": round(float(np.std(mae_l, ddof=1)), 4),
            "Precision@10_mean": round(float(np.mean(p_l)), 4),
            "Precision@10_std": round(float(np.std(p_l, ddof=1)), 4),
            "Recall@10_mean": round(float(np.mean(r_l)), 4),
            "Recall@10_std": round(float(np.std(r_l, ddof=1)), 4),
            "NDCG@10_mean": round(float(np.mean(ndcg_l)), 4),
            "NDCG@10_std": round(float(np.std(ndcg_l, ddof=1)), 4),
            "Coverage": round(float(np.mean(cov_l)), 4),
            "AvgPop": round(float(np.mean(pop_l)), 1),
            "Fit (с)": round(float(np.mean(fit_t)), 2),
            "Rec (с)": round(float(np.mean(rec_t)), 2),
        })
    return pd.DataFrame(results)


def main():
    print("ИССЛЕДОВАТЕЛЬСКИЙ АНАЛИЗ АЛГОРИТМОВ КОЛЛАБОРАТИВНОЙ ФИЛЬТРАЦИИ")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.join(base_dir, "u.data"),
        os.path.join(base_dir, "ml-100k", "u.data"),
        os.path.join(base_dir, "ml-100k", "ml-100k", "u.data"),
    ]
    file_path = next((p for p in possible_paths if os.path.exists(p)), None)
    if not file_path:
        print("ОШИБКА: Файл u.data не найден рядом со скриптом!")
        return

    print_eda_stats(file_path)

    reader = Reader(line_format="user item rating timestamp", sep="\t", rating_scale=(1, 5))
    data = Dataset.load_from_file(file_path, reader=reader)
    raw_ratings = data.raw_ratings
    users_for_strat = [r[0] for r in raw_ratings]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(skf.split(raw_ratings, users_for_strat))

    # Эксперимент 1: Базовое сравнение 5 семейств алгоритмов
    print("\n[2/5] Эксперимент 1: Сравнение базовых моделей (5-Fold Stratified CV)...")
    main_models = {
        "BaselineOnly": lambda: BaselineOnly(bsl_options={"method": "als", "n_epochs": 10, "reg_u": 10, "reg_i": 15}, verbose=False),
        "User-based k-NN": lambda: KNNBasic(k=40, sim_options={"name": "pearson_baseline", "user_based": True}, verbose=False),
        "Item-based k-NN": lambda: KNNBasic(k=40, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
        "SVD": lambda: SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42),
        "NMF": lambda: NMF(n_factors=30, n_epochs=50, random_state=42),
    }
    df_main = run_cv_experiment(data, raw_ratings, folds, main_models)
    df_main.to_csv(os.path.join(base_dir, "results_main.csv"), index=False, encoding="utf-8-sig")
    print(df_main.to_string(index=False))

    # Эксперимент 2: Исследование причин низких показателей kNN (центрирование, k, мера сходства)
    print("\n[3/5] Эксперимент 2: Исследование модификаций kNN (центрирование, k, мера сходства)...")
    knn_models = {
        "KNNBasic (Item, pearson_bsl, k=40)": lambda: KNNBasic(k=40, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
        "KNNWithMeans (Item, pearson_bsl, k=40)": lambda: KNNWithMeans(k=40, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
        "KNNBaseline (Item, pearson_bsl, k=40)": lambda: KNNBaseline(k=40, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
        "KNNBaseline (User, pearson_bsl, k=40)": lambda: KNNBaseline(k=40, sim_options={"name": "pearson_baseline", "user_based": True}, verbose=False),
        "KNNBaseline (Item, cosine, k=40)": lambda: KNNBaseline(k=40, sim_options={"name": "cosine", "user_based": False}, verbose=False),
        "KNNBaseline (Item, pearson_bsl, k=20)": lambda: KNNBaseline(k=20, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
        "KNNBaseline (Item, pearson_bsl, k=80)": lambda: KNNBaseline(k=80, sim_options={"name": "pearson_baseline", "user_based": False}, verbose=False),
    }
    df_knn = run_cv_experiment(data, raw_ratings, folds, knn_models)
    df_knn.to_csv(os.path.join(base_dir, "results_knn_ablation.csv"), index=False, encoding="utf-8-sig")
    print(df_knn.to_string(index=False))

    # Эксперимент 3: Анализ чувствительности SVD к числу латентных факторов
    print("\n[4/5] Эксперимент 3: Чувствительность SVD к числу латентных факторов n_factors...")
    svd_models = {
        f"SVD (f={f})": (lambda nf=f: SVD(n_factors=nf, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42))
        for f in [10, 30, 50, 100, 150]
    }
    df_svd = run_cv_experiment(data, raw_ratings, folds, svd_models)
    df_svd.to_csv(os.path.join(base_dir, "results_svd_factors.csv"), index=False, encoding="utf-8-sig")
    print(df_svd.to_string(index=False))

    # Демонстрация Top-10 для пользователя ID=196
    print("\n[5/5] ДЕМОНСТРАЦИЯ TOP-10 ДЛЯ ПОЛЬЗОВАТЕЛЯ ID=196 (SVD)")
    full_train = data.build_full_trainset()
    svd = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02, random_state=42)
    svd.fit(full_train)

    target_user = "196"
    all_items = set(full_train.all_items())
    user_inner = full_train.to_inner_uid(target_user)
    user_rated = {j for (j, _) in full_train.ur[user_inner]}
    unrated = all_items - user_rated

    preds = [(full_train.to_raw_iid(i), svd.predict(target_user, full_train.to_raw_iid(i)).est) for i in unrated]
    preds.sort(key=lambda x: x[1], reverse=True)

    print(f"Персональные рекомендации Top-10 для пользователя ID={target_user}:")
    for rank, (item_id, score) in enumerate(preds[:10], start=1):
        print(f"  {rank:2d}. Объект ID: {item_id:<5} | Прогноз рейтинга: {score:.2f}")


if __name__ == "__main__":
    main()
