# 原本的代码
# # coding: utf-8
# # @email: enoche.chow@gmail.com

# """
# Main entry
# # UPDATED: 2022-Feb-15
# ##########################
# """

# import os
# import argparse
# from utils.quick_start import quick_start
# os.environ['NUMEXPR_MAX_THREADS'] = '48'


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--dataset', '-d', type=str, default='baby', help='name of datasets')
#     parser.add_argument('--model', '-m', type=str, default='SELFCFED_LGN', help='name of models')

#     config_dict = {
#     }

#     args, _ = parser.parse_known_args()
    
#     quick_start(model=args.model, dataset=args.dataset, config_dict=config_dict, save_model=True)


# coding: utf-8
# @email: enoche.chow@gmail.com

"""
Main entry - 最终 SOTA 固化版
"""

import os
import argparse
from utils.quick_start import quick_start
os.environ['NUMEXPR_MAX_THREADS'] = '48'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 1. 修改默认数据集为 clothing
    parser.add_argument('--dataset', '-d', type=str, default='clothing', help='name of datasets')
    # 2. 修改默认模型为 E-MMKGR
    parser.add_argument('--model', '-m', type=str, default='MMKG', help='name of models')

    # 留空即可，框架会自动去读取你刚才写了 seed: 999 的 .yaml 配置文件
    config_dict = {}

    args, _ = parser.parse_known_args()
    
    print(f"🚀 正在启动 {args.model} 在 {args.dataset} 数据集上的最终训练...")
    print("💾 训练结束后，最佳权重大几率会保存在 saved/ 或类似的目录下！")
    
    # 3. 这里的 save_model=True 是保存权重的核心指令
    quick_start(model=args.model, dataset=args.dataset, config_dict=config_dict, save_model=True)