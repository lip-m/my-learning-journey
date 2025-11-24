import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from xgboost import XGBRegressor
import time

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS']  # 优先尝试微软雅黑
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 读取数据
df = pd.read_csv('E:\日常化计划\团簇数据集\data_csv\data.csv')

print("=== 机器学习预测模型 - 阶段二：数据清洗和模型优化 ===")

# 1. 数据清洗和缺失值处理
print("1. 数据清洗和缺失值处理")

target = 'homo_lumo_gap'

# 检查各列的缺失值
print("缺失值统计:")
missing_data = df.isnull().sum()
print(missing_data[missing_data > 0])

# 移除目标变量的异常值和缺失值
q1 = df[target].quantile(0.01)
q99 = df[target].quantile(0.99)
df_clean = df[(df[target] >= q1) & (df[target] <= q99)].copy()
df_clean = df_clean.dropna(subset=[target])  # 确保目标变量没有缺失值

# 重置索引
df_clean = df_clean.reset_index(drop=True)

print(f"清洗后数据量: {len(df_clean)}")

# 2. 特征工程（处理特征中的缺失值）
print("\n2. 特征工程")

# 选择数值特征，用中位数填充缺失值
numeric_features = ['n_atoms', 'n_val_electrons', 'energy_relative', 'magnetic_moment']
for feature in numeric_features:
    if df_clean[feature].isnull().sum() > 0:
        median_val = df_clean[feature].median()
        df_clean[feature] = df_clean[feature].fillna(median_val)
        print(f"特征 '{feature}' 的 {df_clean[feature].isnull().sum()} 个缺失值已用中位数填充")

# 元素类型编码
element_dummies = pd.get_dummies(df_clean['element_symbol'], prefix='element')

# 组合特征
X = pd.concat([element_dummies, df_clean[numeric_features]], axis=1)
y = df_clean[target]

# 最终检查是否有缺失值
print(f"特征矩阵中缺失值总数: {X.isnull().sum().sum()}")

# 3. 数据集划分
print("\n3. 数据集划分")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=df_clean['element_symbol']
)

print(f"训练集: {X_train.shape[0]} 样本")
print(f"测试集: {X_test.shape[0]} 样本")

# 4. 创建能处理缺失值的模型管道
print("\n4. 比较不同机器学习算法（使用管道处理缺失值）")

# 为需要标准化和填充缺失值的模型创建管道
models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('regressor', GradientBoostingRegressor(n_estimators=100, random_state=42))
    ]),
    'SVM': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('regressor', SVR(kernel='rbf', C=1.0))
    ]),
    'Neural Network': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('regressor', MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42))
    ])
}

results = []

for name, model in models.items():
    try:
        start_time = time.time()
        # 训练模型
        model.fit(X_train, y_train)
        # 预测
        y_pred = model.predict(X_test)
        # 评估
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        training_time = time.time() - start_time
        results.append({
            'Model': name,
            'MAE': mae,
            'R2': r2,
            'Training Time (s)': training_time
        })
        print(f"{name:20} | MAE: {mae:.4f} | R²: {r2:.4f} | Time: {training_time:.1f}s")
    except Exception as e:
        print(f"{name:20} | 错误: {str(e)[:50]}...")

# 显示结果比较
if results:
    results_df = pd.DataFrame(results)
    print("\n=== 算法性能比较 ===")
    print(results_df.sort_values('MAE'))

    # 可视化比较
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    sns.barplot(data=results_df, x='Model', y='MAE')
    plt.title('模型MAE比较')
    plt.xticks(rotation=45)

    plt.subplot(1, 2, 2)
    sns.barplot(data=results_df, x='Model', y='R2')
    plt.title('模型R²比较')
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.close()

    # 5. 选择最佳模型进行深入分析
    print("\n5. 最佳模型深入分析")

    # 使用随机森林进行深入分析（通常性能好且稳定）
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    y_pred_rf = rf_model.predict(X_test)
    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    r2_rf = r2_score(y_test, y_pred_rf)

    print(f"随机森林最终性能: MAE = {mae_rf:.4f}, R² = {r2_rf:.4f}")

    # 特征重要性分析
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    # 可视化前20个重要特征
    plt.figure(figsize=(12, 8))
    top_features = feature_importance.head(20)
    sns.barplot(data=top_features, x='importance', y='feature')
    plt.title('Top 20 Feature Importance for HOMO-LUMO Gap Prediction')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.close()

    print("\n前20个重要特征:")
    print(top_features.head(20))

    # 6. 预测结果可视化
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.scatter(y_test, y_pred_rf, alpha=0.5)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual HOMO-LUMO Gap (eV)')
    plt.ylabel('Predicted HOMO-LUMO Gap (eV)')
    plt.title(f'Prediction Results (MAE={mae_rf:.3f}eV, R²={r2_rf:.3f})')

    plt.subplot(1, 3, 2)
    errors = y_pred_rf - y_test
    plt.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('Prediction Error (eV)')
    plt.ylabel('Frequency')
    plt.title('Prediction Error Distribution')

    plt.subplot(1, 3, 3)
    # 修复索引问题：直接使用测试集的索引
    test_indices = y_test.index
    test_elements = df_clean.loc[test_indices, 'element_symbol']

    # 确保索引匹配
    if len(test_elements) == len(errors):
        error_by_element = pd.DataFrame({
            'element': test_elements,
            'error': abs(errors)
        }).groupby('element')['error'].mean().sort_values(ascending=False).head(10)

        error_by_element.plot(kind='bar')
        plt.title('MAE by Element (Top 10)')
        plt.ylabel('Mean Absolute Error (eV)')
        plt.xticks(rotation=45)
    else:
        # 如果索引不匹配，使用简单的元素分布图
        element_counts = test_elements.value_counts().head(10)
        element_counts.plot(kind='bar')
        plt.title('Top 10 Elements in Test Set')
        plt.ylabel('Count')
        plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig('final_analysis.png')
    plt.close()

    print("\n=== 分析完成 ===")
    print("下一步：可以开始撰写论文，或进一步优化特征工程")

else:
    print("没有模型成功运行，请检查数据格式")