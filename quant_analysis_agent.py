
import tushare as ts
import pandas as pd
from openai import OpenAI
import json

# ==========================================
# 1. 配置中心 (请在此处填写您的 Token)
# ==========================================
# Tushare 接口 Token (需积分大于 120)
TUSHARE_TOKEN = 'YOUR_TUSHARE_TOKEN'

# DeepSeek API 配置
DEEPSEEK_API_KEY = 'YOUR_DEEPSEEK_API_KEY'
DEEPSEEK_BASE_URL = 'https://api.deepseek.com'
MODEL_NAME = 'deepseek-chat' # 可选: deepseek-reasoner

# ==========================================
# 2. 数据处理与特征提纯
# ==========================================
class QuantAnalyst:
    def __init__(self, ts_token, ds_api_key, ds_base_url):
        ts.set_token(ts_token)
        self.pro = ts.pro_api()
        self.client = OpenAI(api_key=ds_api_key, base_url=ds_base_url)

    def get_refined_data(self, ts_code, start_date, end_date):
        """
        获取半年数据(120天)进行前复权处理，并提纯特征点。
        """
        # 获取前复权行情
        df = ts.pro_bar(ts_code=ts_code, start_date=start_date, end_date=end_date, adj='qfq')
        
        if df is None or df.empty:
            raise ValueError(f"无法获取标的 {ts_code} 的数据，请检查权限或积分。")

        # 120天窗口正序化
        df = df.head(120).sort_values('trade_date').reset_index(drop=True)

        # 计算指标: MACD
        exp1 = df['close'].ewm(span=12, adjust=False).mean()
        exp2 = df['close'].ewm(span=26, adjust=False).mean()
        df['MACD_DIF'] = exp1 - exp2
        df['MACD_DEA'] = df['MACD_DIF'].ewm(span=9, adjust=False).mean()
        df['MACD_HIST'] = 2 * (df['MACD_DIF'] - df['MACD_DEA'])

        # 计算指标: KDJ
        low_list = df['low'].rolling(9, min_periods=1).min()
        high_list = df['high'].rolling(9, min_periods=1).max()
        rsv = (df['close'] - low_list) / (high_list - low_list) * 100
        df['KDJ_K'] = rsv.ewm(com=2, adjust=False).mean()
        df['KDJ_D'] = df['KDJ_K'].ewm(com=2, adjust=False).mean()
        df['KDJ_J'] = 3 * df['KDJ_K'] - 2 * df['KDJ_D']

        # 提取长周期特征 (120日)
        max_idx = df['high'].idxmax()
        min_idx = df['low'].idxmin()
        ma_60 = round(df['close'].rolling(60).mean().iloc[-1], 3)

        historical_features = {
            "120日最高价": f"{df.loc[max_idx, 'high']} (日期: {df.loc[max_idx, 'trade_date']})",
            "120日最低价": f"{df.loc[min_idx, 'low']} (日期: {df.loc[min_idx, 'trade_date']})",
            "当前60日均线值": ma_60
        }

        # 截取近15日明细
        recent_data = df.tail(15).round(3)
        cols = ['trade_date', 'close', 'high', 'low', 'vol', 'MACD_DIF', 'MACD_DEA', 'MACD_HIST', 'KDJ_K', 'KDJ_D', 'KDJ_J']
        recent_json = recent_data[cols].to_json(orient='records', force_ascii=False)

        return historical_features, recent_json

    def run_analysis(self, ts_code, start_date, end_date, cost_basis):
        """
        两步推演逻辑：客观分析 + 持仓策略。
        """
        features, details = self.get_refined_data(ts_code, start_date, end_date)

        system_prompt = (
            "你是一个专注实战的量化策略分析师。\n"
            "规则：\n"
            "1. 禁止使用含糊术语，必须提供具体支撑/压力位数值。\n"
            "2. 强制将客观盘面判断与个人持仓成本分离。\n"
            "3. 必须给出明确的操作动作 (加仓/减仓/清仓/观望)。"
        )

        user_prompt = f"""
分析标的: {ts_code}

【长周期(120日)关键特征】
- 120日最高点: {features['120日最高价']}
- 120日最低点: {features['120日最低价']}
- 当前60日均线: {features['当前60日均线值']}

【近15日量价明细】
{details}

请执行以下两步独立推演：

第一步：客观技术面判定（完全忽略持仓成本）
基于长周期极值与近15日指标走势，给出客观的支撑位与压力位判断。

第二步：实战操作与风控策略
当前持仓成本线为: {cost_basis}
结合客观走势，针对该成本位置给出明确的操作建议，并设定具体的止损与止盈点位。
"""

        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1
        )
        return response.choices[0].message.content

# ==========================================
# 3. 运行入口
# ==========================================
if __name__ == "__main__":
    analyst = QuantAnalyst(TUSHARE_TOKEN, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL)
    
    # 示例标的参数
    target_stock = "603806.SH" # 福斯特
    analysis_report = analyst.run_analysis(
        ts_code=target_stock,
        start_date="20251001",
        end_date="20260429",
        cost_basis=16.57
    )
    
    print("\n" + "="*30)
    print(f" {target_stock} 深度量化分析报告")
    print("="*30)
    print(analysis_report)
