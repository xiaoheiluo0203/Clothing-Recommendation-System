import matplotlib.pyplot as plt
import os

def plot_training_curve(log_file_path):
    print(f"正在解析日志文件: {log_file_path} ...")
    
    valid_recall_20, valid_ndcg_20 = [], []
    test_recall_20, test_ndcg_20 = [], []
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line_lower = line.lower()
                
                # 🚨 修复 Bug 的地方 🚨
                # 绝对不能用 "best valid" 作为跳出条件了！
                # 换成真正的结尾独有标志 "finished training" 或 "all over"
                if "finished training" in line_lower or "all over" in line_lower:
                    break
                
                # ================== 提取 Valid 数据 ==================
                if "valid result:" in line_lower or "valid:" in line_lower:
                    if "recall@20:" in line_lower:
                        parts = line_lower.replace(':', ' ').split()
                        try:
                            r20_idx = parts.index("recall@20")
                            valid_recall_20.append(float(parts[r20_idx + 1]))
                            n20_idx = parts.index("ndcg@20")
                            valid_ndcg_20.append(float(parts[n20_idx + 1]))
                        except (ValueError, IndexError):
                            pass
                    else:
                        next_line = next(f, "").lower()
                        if "recall@20:" in next_line:
                            parts = next_line.replace(':', ' ').split()
                            try:
                                r20_idx = parts.index("recall@20")
                                valid_recall_20.append(float(parts[r20_idx + 1]))
                                n20_idx = parts.index("ndcg@20")
                                valid_ndcg_20.append(float(parts[n20_idx + 1]))
                            except (ValueError, IndexError):
                                pass

                # ================== 提取 Test 数据 ==================
                elif "test result:" in line_lower or "test:" in line_lower:
                    if "recall@20:" in line_lower:
                        parts = line_lower.replace(':', ' ').split()
                        try:
                            r20_idx = parts.index("recall@20")
                            test_recall_20.append(float(parts[r20_idx + 1]))
                            n20_idx = parts.index("ndcg@20")
                            test_ndcg_20.append(float(parts[n20_idx + 1]))
                        except (ValueError, IndexError):
                            pass
                    else:
                        next_line = next(f, "").lower()
                        if "recall@20:" in next_line:
                            parts = next_line.replace(':', ' ').split()
                            try:
                                r20_idx = parts.index("recall@20")
                                test_recall_20.append(float(parts[r20_idx + 1]))
                                n20_idx = parts.index("ndcg@20")
                                test_ndcg_20.append(float(parts[n20_idx + 1]))
                            except (ValueError, IndexError):
                                pass

    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {log_file_path}")
        return

    # 检查是否抓取到数据
    if len(valid_recall_20) == 0:
        print("❌ 未能在日志中提取到指标，请检查日志格式！")
        return

    print(f"✅ 成功提取到 {len(valid_recall_20)} 轮 Valid 数据，{len(test_recall_20)} 轮 Test 数据！")

    # ==========================================
    # 开始绘制“论文级”双子图
    # ==========================================
    epochs_valid = range(1, len(valid_recall_20) + 1)
    epochs_test = range(1, len(test_recall_20) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # -------- 图 1：绘制 Recall@20 --------
    ax1.plot(epochs_valid, valid_recall_20, label='Valid Recall@20', color='royalblue', linewidth=2, linestyle='--')
    if test_recall_20:
        ax1.plot(epochs_test, test_recall_20, label='Test Recall@20', color='crimson', linewidth=2)
        # 标记出 Test 的最高点
        best_test_r20 = max(test_recall_20)
        best_epoch_r20 = test_recall_20.index(best_test_r20) + 1
        ax1.scatter(best_epoch_r20, best_test_r20, color='gold', s=100, zorder=5, edgecolors='black')
        # 把文字往下挪一点，免得挡住点
        ax1.annotate(f'Best: {best_test_r20:.4f}\n(Epoch {best_epoch_r20})', (best_epoch_r20, best_test_r20), 
                     textcoords="offset points", xytext=(0,-35), ha='center', fontsize=10, fontweight='bold')
    
    ax1.set_title('Model Performance: Recall@20 over Epochs', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Evaluation Steps (Epochs)', fontsize=12)
    ax1.set_ylabel('Recall@20', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.7)
    
    # -------- 图 2：绘制 NDCG@20 --------
    ax2.plot(epochs_valid, valid_ndcg_20, label='Valid NDCG@20', color='royalblue', linewidth=2, linestyle='--')
    if test_ndcg_20:
        ax2.plot(epochs_test, test_ndcg_20, label='Test NDCG@20', color='crimson', linewidth=2)
        # 标记出 Test 的最高点
        best_test_n20 = max(test_ndcg_20)
        best_epoch_n20 = test_ndcg_20.index(best_test_n20) + 1
        ax2.scatter(best_epoch_n20, best_test_n20, color='gold', s=100, zorder=5, edgecolors='black')
        ax2.annotate(f'Best: {best_test_n20:.4f}\n(Epoch {best_epoch_n20})', (best_epoch_n20, best_test_n20), 
                     textcoords="offset points", xytext=(0,-35), ha='center', fontsize=10, fontweight='bold')

    ax2.set_title('Model Performance: NDCG@20 over Epochs', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Evaluation Steps (Epochs)', fontsize=12)
    ax2.set_ylabel('NDCG@20', fontsize=12)
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle=':', alpha=0.7)
    
    plt.tight_layout()
    save_name = 'training_curve_analysis.png'
    plt.savefig(save_name, dpi=300, bbox_inches='tight') 
    print(f"\n📈 漂亮！折线图已生成并保存为: {os.path.join(os.getcwd(), save_name)}")

if __name__ == "__main__":
    # 继续使用你跑出来的巅峰日志文件
    log_path = "/data/lfy/E-MMKGR_-main/log/MMKG/MMKG-clothing-Apr-02-2026-14-04-41.log"
    plot_training_curve(log_path)