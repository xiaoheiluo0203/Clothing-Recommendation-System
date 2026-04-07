import optuna
import logging
from utils.quick_start import quick_start

# 关闭底层啰嗦的日志
logging.getLogger().setLevel(logging.ERROR)

# ==============================================================================
# 🛡️ 绝对防御版 FIXED_CONFIG (完全锁死你的 SOTA 基本盘)
# ==============================================================================
FIXED_CONFIG = {
    # 调参加速配置
    'save_model': False,    
    'stopping_step': 30,    
    
    # 基础多模态配置
    'is_multimodal_model': True,
    'embedding_size': 64,
    'use_image': True,
    'use_text': True,
    'use_review': False,
    'use_llm': False,
    'use_kg': True,
    'use_kg_loss': True,
    'indices_k': 10,
    'item_n_layers': 1,
    'mm_image_weight': 0.1,
    'batch_size_kg': 2048,
    
    # 🏆 最核心的图拓扑结构（锁死，绝不让 Optuna 瞎改）
    'n_layers': 2,
    'kg_layer_n': 1,
    'knn_k': 10,
    'kg_reg_weight': 0.0001
}

# ==============================================================================
# 🎛️ 动态搜索空间 (SEARCH_SPACE)
# 针对 FITMM 优化的 3 个最敏感参数
# ==============================================================================
SEARCH_SPACE = {
    'learning_rate': {'type': 'float', 'low': 1e-4, 'high': 1e-2, 'log': True},
    'hidden_dropout_prob': {'type': 'float', 'low': 0.0, 'high': 0.5},
    'reg_weight': {'type': 'float', 'low': 1e-4, 'high': 1e-1, 'log': True},
}
# ==============================================================================

def objective(trial):
    config_dict = FIXED_CONFIG.copy()
    
    # 🤖 引擎核心：自动解析搜索空间
    for param_name, rules in SEARCH_SPACE.items():
        p_type = rules.get('type', 'float')
        
        if p_type == 'float':
            config_dict[param_name] = trial.suggest_float(
                param_name, rules['low'], rules['high'], log=rules.get('log', False)
            )
        elif p_type == 'int':
            config_dict[param_name] = trial.suggest_int(
                param_name, rules['low'], rules['high']
            )
        elif p_type == 'categorical':
            config_dict[param_name] = trial.suggest_categorical(
                param_name, rules['choices']
            )

    print(f"\n🚀 [Trial {trial.number}] 启动测试: LR={config_dict['learning_rate']:.5f}, "
          f"Dropout={config_dict['hidden_dropout_prob']:.2f}, Reg={config_dict['reg_weight']:.5f}")
    
    try:
        # 🏃‍♂️ 注入参数，启动训练
        test_results = quick_start(
            model='MMKG', 
            dataset='clothing', 
            config_dict=config_dict, 
            save_model=False
        )
        
        # 📊 提取并记录成绩单
        target_score = test_results.get('recall@20', 0.0)
        
        trial.set_user_attr("Recall@10", test_results.get('recall@10', 0.0))
        trial.set_user_attr("Recall@50", test_results.get('recall@50', 0.0))
        trial.set_user_attr("NDCG@10", test_results.get('ndcg@10', 0.0))
        trial.set_user_attr("NDCG@20", test_results.get('ndcg@20', 0.0))
        
        print(f"📊 Trial {trial.number} 完赛 -> Recall@20: {target_score:.4f}, NDCG@20: {test_results.get('ndcg@20', 0.0):.4f}")
        
    except Exception as e:
        print(f"❌ 运行崩溃，剪枝此参数组合。报错: {e}")
        raise optuna.TrialPruned() 

    return target_score

if __name__ == "__main__":
    study = optuna.create_study(direction="maximize", study_name="FITMM_SOTA_Tuning")
    
    print("==========================================================")
    print("🤖 SOTA 守护版 Optuna 调参引擎已启动！")
    print("==========================================================")
    
    # 开始搜参，挂机跑 30 次
    study.optimize(objective, n_trials=30)
    
    print("\n🎉================ 调参大决战结束 ================")
    best_trial = study.best_trial
    
    print("🏆 发现【最佳超参数组合】：")
    for key, value in best_trial.params.items():
        print(f"    {key}: {value}")
        
    print("\n📈 巅峰全面成绩单：")
    print(f"    ⭐ Recall@20 (主目标): {best_trial.value:.4f}")
    for key, value in best_trial.user_attrs.items():
        print(f"    - {key}: {value:.4f}")
    print("==================================================\n")