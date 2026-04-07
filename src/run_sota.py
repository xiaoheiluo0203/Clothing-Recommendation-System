import logging
from utils.quick_start import quick_start

# ==============================================================================
# 📢 关键修改 1：移除静音，恢复详细日志！
# 这样你就能在终端里重新看到每一个 epoch 的 Loss 下降和验证集评估过程了
# ==============================================================================
logging.getLogger().setLevel(logging.INFO)

# ==============================================================================
# 🏆 终极 SOTA 配置字典 (基础盘 + 黄金参数)
# ==============================================================================
SOTA_CONFIG = {
    # 📢 关键修改 2：开启模型保存！
    # 既然是最佳参数，跑完一定要把 .pth 权重文件留在硬盘里
    'save_model': True,    
    'stopping_step': 30,    
    
    # --- 基础多模态配置 ---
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
    'mm_image_weight': 0.1,  # ⚠️ 注意：等我们下一步加 MoMoK 时，这个静态权重就会被彻底废弃
    'batch_size_kg': 2048,
    
    # --- 最核心的图拓扑结构 ---
    'n_layers': 2,
    'kg_layer_n': 1,
    'knn_k': 10,
    'kg_reg_weight': 0.0001,
    
    # ==================================================
    # 🥇 Optuna 爆肝 30 轮为你找到的最佳参数
    # ==================================================
    'learning_rate': 0.0006463869184119515,
    'hidden_dropout_prob': 0.299585256174959,
    'reg_weight': 0.09698787329568642
}

if __name__ == "__main__":
    print("==========================================================")
    print("🚀 启动 FITMM SOTA 基座单次验证运行 ...")
    print("==========================================================")
    
    # 🏃‍♂️ 注入配置，启动标准的单次训练
    test_results = quick_start(
        model='MMKG', 
        dataset='clothing', 
        config_dict=SOTA_CONFIG, 
        save_model=True
    )
    
    print("\n🎉================ 验证大决战结束 ================")
    print(f"⭐ 最终复现的 Recall@20: {test_results.get('recall@20', 0.0):.4f}")
    print(f"⭐ 最终复现的 NDCG@20: {test_results.get('ndcg@20', 0.0):.4f}")
    print("==========================================================")