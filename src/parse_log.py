import re
import matplotlib.pyplot as plt
import os

def parse_grid_search_log(log_file_path):
    # 正则表达式：匹配超参数
    param_pattern = re.compile(r"Parameters:\[(.*?)\]=\((.*?)\)")
    
    # 正则表达式：一口气抓取所有的 Recall 和 NDCG
    metric_pattern = re.compile(
        r"recall@5:\s*([0-9\.]+)\s*recall@10:\s*([0-9\.]+)\s*recall@20:\s*([0-9\.]+)\s*recall@50:\s*([0-9\.]+)\s*"
        r"ndcg@5:\s*([0-9\.]+)\s*ndcg@10:\s*([0-9\.]+)\s*ndcg@20:\s*([0-9\.]+)\s*ndcg@50:\s*([0-9\.]+)"
    )
    
    results = []
    current_params_str = ""
    best_test_recall20 = 0
    best_test_metrics = {}
    
    print(f"正在解析日志文件: {log_file_path} ...")
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {log_file_path}，请确保路径正确。")
        return
        
    # =========================================================
    # 1. 解析日志，提取数据
    # =========================================================
    for i, line in enumerate(lines):
        param_match = param_pattern.search(line)
        if param_match:
            # 保存上一组的最高记录
            if best_test_recall20 > 0:
                results.append({
                    "params_str": current_params_str,
                    "metrics": best_test_metrics
                })
            
            keys = param_match.group(1).replace("'", "").replace(" ", "").split(",")
            vals = param_match.group(2).replace("'", "").replace(" ", "").split(",")
            current_params = dict(zip(keys, vals))
            # 过滤掉 seed，拼装展示用的字符串
            display_params = {k: v for k, v in current_params.items() if k != 'seed'}
            current_params_str = ", ".join([f"{k}={v}" for k, v in display_params.items()])
            
            # 重置当前组的最高记录
            best_test_recall20 = 0
            best_test_metrics = {}
            
        if "test result:" in line:
            if i + 1 < len(lines):
                m = metric_pattern.search(lines[i+1])
                if m:
                    r5, r10, r20, r50 = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
                    n5, n10, n20, n50 = float(m.group(5)), float(m.group(6)), float(m.group(7)), float(m.group(8))
                    
                    # 以 R@20 作为提取每个配置“最佳Epoch”的初步锚点
                    if r20 > best_test_recall20:
                        best_test_recall20 = r20
                        best_test_metrics = {
                            'r5': r5, 'r10': r10, 'r20': r20, 'r50': r50,
                            'n5': n5, 'n10': n10, 'n20': n20, 'n50': n50
                        }

    # 保存最后一组数据
    if best_test_recall20 > 0:
        results.append({"params_str": current_params_str, "metrics": best_test_metrics})

    if not results:
        print("❌ 未能提取到有效数据，请检查日志格式。")
        return

    # =========================================================
    # 2. 多目标综合评估 (排名积分法 Rank Sum)
    # =========================================================
    for res in results:
        res['rank_sum'] = 0
        
    metric_keys = ['r5', 'n5', 'r10', 'n10', 'r20', 'n20', 'r50', 'n50']
    
    # 对 8 个指标分别独立排名并累加积分
    for mk in metric_keys:
        results.sort(key=lambda x: x['metrics'][mk], reverse=True) # 数值越大越好
        for rank, res in enumerate(results):
            res['rank_sum'] += (rank + 1) # 第1名得1分，分数越小越强
            
    # 最终按总排名分升序排列
    results.sort(key=lambda x: x['rank_sum'])

    # =========================================================
    # 3. 终端打印 & 保存【综合 Top 5】
    # =========================================================
    log_name = os.path.basename(log_file_path)
    print("\n" + "="*85)
    print(f"🏆 综合实力霸榜！基于【排名积分法】提取的综合最强 Top 5：")
    print("="*85)
    
    overall_txt_path = "top5_overall_configs.txt"
    with open(overall_txt_path, 'w', encoding='utf-8') as f:
        f.write("=================================================================\n")
        f.write("🌟 Overall Best Configurations (Based on Rank Sum of All 8 Metrics)\n")
        f.write(f"Log File: {log_name}\n")
        f.write("=================================================================\n\n")
        
        for idx, res in enumerate(results[:5]):
            m = res['metrics']
            # 终端打印
            print(f"👑 综合 Rank {idx+1} (总名次积分: {res['rank_sum']}):")
            print(f"   ⚙️ 参数: {res['params_str']}")
            print(f"   📈 Recall: @5={m['r5']:.4f}  |  @10={m['r10']:.4f}  |  @20={m['r20']:.4f}  |  @50={m['r50']:.4f}")
            print(f"   📊 NDCG  : @5={m['n5']:.4f}  |  @10={m['n10']:.4f}  |  @20={m['n20']:.4f}  |  @50={m['n50']:.4f}")
            print("-" * 85)
            # 写入文件
            f.write(f"👑 Overall Rank {idx+1} (Total Rank Penalty: {res['rank_sum']})\n")
            f.write(f"Hyperparameters: {res['params_str']}\n")
            f.write(f"Test Recall : @5={m['r5']:.4f}  |  @10={m['r10']:.4f}  |  @20={m['r20']:.4f}  |  @50={m['r50']:.4f}\n")
            f.write(f"Test NDCG   : @5={m['n5']:.4f}  |  @10={m['n10']:.4f}  |  @20={m['n20']:.4f}  |  @50={m['n50']:.4f}\n\n")

    # =========================================================
    # 4. 保存【各单项指标 Top 10】详细表
    # =========================================================
    detail_txt_path = "top10_configs_all_metrics.txt"
    metric_names = {
        'r5': 'Recall@5', 'n5': 'NDCG@5', 'r10': 'Recall@10', 'n10': 'NDCG@10',
        'r20': 'Recall@20', 'n20': 'NDCG@20', 'r50': 'Recall@50', 'n50': 'NDCG@50'
    }

    with open(detail_txt_path, 'w', encoding='utf-8') as f:
        f.write("=================================================================\n")
        f.write(f"Hyperparameter Search Results (Top 10 for EACH Metric)\n")
        f.write(f"Log File: {log_name}\n")
        f.write("=================================================================\n\n")

        for key, name in metric_names.items():
            results.sort(key=lambda x: x['metrics'][key], reverse=True)
            f.write(f"🌟【 按照 {name} 排序的 Top 10 配置 】🌟\n")
            f.write("="*85 + "\n")
            for idx, res in enumerate(results[:10]):
                m = res['metrics']
                f.write(f"🏆 Rank {idx+1} ({name}: {m[key]:.4f})\n")
                f.write(f"Hyperparameters: {res['params_str']}\n")
                f.write(f"Test Recall : @5={m['r5']:.4f}  |  @10={m['r10']:.4f}  |  @20={m['r20']:.4f}  |  @50={m['r50']:.4f}\n")
                f.write(f"Test NDCG   : @5={m['n5']:.4f}  |  @10={m['n10']:.4f}  |  @20={m['n20']:.4f}  |  @50={m['n50']:.4f}\n")
                f.write("-" * 85 + "\n")
            f.write("\n\n")

    print(f"\n📝 文本数据已保存: \n 1. {overall_txt_path} (综合Top5)\n 2. {detail_txt_path} (各指标Top10)")

    # =========================================================
    # 5. 绘制可视化图表 (加入动态稀疏化逻辑)
    # =========================================================
    # 绘图前，必须确保 results 按照 rank_sum 重新排好序，这样红点高亮的才是【综合第一】
    results.sort(key=lambda x: x['rank_sum'])
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    k_list = [5, 10, 20, 50]
    axes = axes.flatten()
    
    for idx, k in enumerate(k_list):
        ax = axes[idx]
        r_key = f'r{k}'
        n_key = f'n{k}'
        
        recalls = [r['metrics'][r_key] for r in results]
        ndcgs = [r['metrics'][n_key] for r in results]
        
        # 稀疏化技巧 1：缩小点尺寸 (s=20)
        ax.scatter(recalls, ndcgs, alpha=0.6, c='royalblue', edgecolors='w', s=20)
        
        # 高亮综合第一名 (Best Overall Config)
        best = results[0]['metrics']
        ax.scatter([best[r_key]], [best[n_key]], color='crimson', s=150, zorder=5)
        ax.annotate("Overall Top 1", (best[r_key], best[n_key]), 
                     textcoords="offset points", xytext=(0,12), ha='center', color='crimson', fontweight='bold')

        # 稀疏化技巧 2：动态计算边距并放大坐标轴范围 (留白 15%)
        x_margin = (max(recalls) - min(recalls)) * 0.15
        y_margin = (max(ndcgs) - min(ndcgs)) * 0.15
        # 防止所有点一样导致 margin 为 0 的边界情况
        x_margin = x_margin if x_margin > 0 else 0.005
        y_margin = y_margin if y_margin > 0 else 0.005
        
        ax.set_xlim(min(recalls) - x_margin, max(recalls) + x_margin)
        ax.set_ylim(min(ndcgs) - y_margin, max(ndcgs) + y_margin)

        ax.set_title(f"Test Recall@{k} vs Test NDCG@{k}", fontsize=14, pad=10)
        ax.set_xlabel(f"Test Recall@{k}", fontsize=12)
        ax.set_ylabel(f"Test NDCG@{k}", fontsize=12)
        ax.grid(True, linestyle='--', alpha=0.4)
        
        if idx == 0:
            legend_elements = [plt.Line2D([0], [0], marker='o', color='crimson', linestyle='None', markersize=10, label='Best Config (Rank Sum)')]
            ax.legend(handles=legend_elements, loc='upper left')
            
    plt.suptitle(f"Multi-Modal Knowledge Graph Recommendation\nHyperparameter Search Analysis ({len(results)} Configs)", 
                 fontsize=18, fontweight='bold', y=1.02)
    
    # 增加子图间距
    plt.tight_layout(pad=3.0)
    fig_name = "grid_search_all_metrics_analysis_sparse.png"
    plt.savefig(fig_name, dpi=300, bbox_inches='tight')
    print(f"📈 稀疏化全指标可视化大图已生成并保存为: {fig_name}")

if __name__ == "__main__":
    # 填入你实际的日志路径
    parse_grid_search_log("/data/lfy/E-MMKGR_-main/log/MMKG/MMKG-clothing-Mar-27-2026-15-53-44.log")